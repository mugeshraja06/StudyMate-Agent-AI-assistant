from pathlib import Path
from io import BytesIO
import re
import zipfile
import pymupdf as fitz
from docx import Document
import trafilatura
from .config import MAX_ZIP_FILES, MAX_ZIP_UNCOMPRESSED_MB, CHUNK_SIZE, CHUNK_OVERLAP

ALLOWED = {'.pdf', '.docx', '.txt', '.md'}
_PAGE_MARKER_RE = re.compile(r'^\[Page\s+(\d+)\]\s*$')
_SENTENCE_SPLIT_RE = re.compile(r'(?<=[.!?])\s+')


def _decode_text(data):
    for enc in ('utf-8-sig', 'utf-8', 'cp1252'):
        try: return data.decode(enc)
        except UnicodeDecodeError: pass
    return data.decode('utf-8', errors='replace')


def read_file(filename, data):
    ext = Path(filename).suffix.lower()
    if ext == '.pdf':
        doc = fitz.open(stream=data, filetype='pdf')
        return '\n\n'.join(f'[Page {i+1}]\n{page.get_text()}' for i, page in enumerate(doc))
    if ext == '.docx':
        doc = Document(BytesIO(data))
        parts = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                parts.append(' | '.join(c.text.replace('\n', ' ') for c in row.cells))
        return '\n'.join(parts)
    if ext in {'.txt', '.md'}: return _decode_text(data)
    raise ValueError(f'Unsupported file type: {ext}')


def read_zip(data):
    results = []
    with zipfile.ZipFile(BytesIO(data)) as zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        if len(infos) > MAX_ZIP_FILES: raise ValueError(f'ZIP contains more than {MAX_ZIP_FILES} files.')
        total = sum(i.file_size for i in infos)
        if total > MAX_ZIP_UNCOMPRESSED_MB * 1024 * 1024: raise ValueError('ZIP expands beyond the allowed size limit.')
        for info in infos:
            p = Path(info.filename)
            # Reject absolute paths, traversal, and links. Files are read in memory, never extracted.
            if p.is_absolute() or '..' in p.parts or info.external_attr >> 16 & 0o170000 == 0o120000:
                raise ValueError('ZIP contains an unsafe path or symbolic link.')
            if p.suffix.lower() in ALLOWED:
                raw = zf.read(info)
                text = read_file(p.name, raw)
                if text.strip(): results.append((p.name, text))
    return results


def read_url(url):
    # Basic SSRF guard. Redirect targets are also checked by validating the final URL.
    from urllib.parse import urlparse
    import ipaddress, socket, requests
    def safe(u):
        parsed = urlparse(u)
        if parsed.scheme not in ('http', 'https') or not parsed.hostname: return False
        host = parsed.hostname.lower()
        if host in ('localhost',) or host.endswith('.local'): return False
        try:
            for item in socket.getaddrinfo(host, None):
                ip = ipaddress.ip_address(item[4][0])
                if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved: return False
        except Exception: return False
        return True
    if not safe(url): raise ValueError('URL is not allowed. Use a public HTTP/HTTPS website.')
    r = requests.get(url, timeout=15, headers={'User-Agent':'AI-StudyMate/1.0'}, allow_redirects=True, stream=True)
    if not safe(r.url): raise ValueError('Website redirected to a non-public address.')
    length = int(r.headers.get('Content-Length', '0') or 0)
    if length > 10 * 1024 * 1024: raise ValueError('Website response is too large.')
    content = r.content
    if len(content) > 10 * 1024 * 1024: raise ValueError('Website response is too large.')
    extracted = trafilatura.extract(content, url=r.url, include_tables=True)
    if not extracted: raise ValueError('Could not extract readable article text from this URL.')
    return extracted


def _split_long_paragraph(para, size, overlap):
    """Split a paragraph larger than `size` on sentence, then word boundaries."""
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(para) if s.strip()]
    pieces = []
    current = ''
    for sentence in sentences:
        candidate = f'{current} {sentence}'.strip() if current else sentence
        if len(candidate) <= size:
            current = candidate
            continue
        if current:
            pieces.append(current)
            tail = _overlap_tail(current, overlap)
            current = ''
        else:
            tail = ''
        if len(sentence) <= size:
            combined = f'{tail} {sentence}'.strip() if tail else sentence
            current = combined if len(combined) <= size else sentence
        else:
            # Fall back to word-aware slicing (never splits normal words mid-token).
            words = sentence.split()
            buf = ''
            for word in words:
                cand = f'{buf} {word}'.strip() if buf else word
                if len(cand) <= size:
                    buf = cand
                else:
                    if buf:
                        pieces.append(buf)
                        w_tail = _overlap_tail(buf, overlap)
                    else:
                        w_tail = ''
                    if len(word) > size:
                        start = 0
                        while start < len(word):
                            part = word[start:start + size]
                            if part.strip():
                                pieces.append(part)
                            if start + size >= len(word):
                                break
                            start += max(1, size - overlap)
                        buf = ''
                    else:
                        cand_tail = f'{w_tail} {word}'.strip() if w_tail else word
                        buf = cand_tail if len(cand_tail) <= size else word
            current = buf
    if current:
        pieces.append(current)
    return pieces


def _overlap_tail(text, overlap):
    """Take up to `overlap` trailing characters starting at a word boundary."""
    if not text or overlap <= 0:
        return ''
    if len(text) <= overlap:
        return text
    snippet = text[-overlap:]
    space_idx = snippet.find(' ')
    if space_idx != -1 and space_idx < len(snippet) - 1:
        return snippet[space_idx + 1:].strip()
    return snippet.strip()


def chunk_text_with_meta(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Sentence- and paragraph-aware chunking that tracks PDF `[Page N]` markers.

    Returns a list of ``(chunk_text, metadata)`` tuples. ``metadata`` contains
    ``{'page': int}`` only when real PDF page markers are present.
    """
    lines = [p.strip() for p in (text or '').splitlines() if p.strip()]
    results = []
    current = ''
    current_page = None
    chunk_page = None

    def flush():
        nonlocal current, chunk_page
        if current.strip():
            meta = {'page': chunk_page} if chunk_page is not None else {}
            results.append((current.strip(), meta))
        current = ''
        chunk_page = None

    for line in lines:
        marker = _PAGE_MARKER_RE.match(line)
        if marker:
            new_page = int(marker.group(1))
            if current.strip():
                flush()
            current_page = new_page
            continue

        if chunk_page is None and current_page is not None:
            chunk_page = current_page

        candidate = (current + '\n' + line).strip() if current else line
        if len(candidate) <= size:
            current = candidate
            continue

        if current:
            prev_page = chunk_page
            tail = _overlap_tail(current, overlap)
            flush()
            chunk_page = current_page if current_page is not None else prev_page
        else:
            tail = ''

        if len(line) > size:
            for piece in _split_long_paragraph(line, size, overlap):
                meta = {'page': current_page} if current_page is not None else {}
                results.append((piece, meta))
            current = ''
            chunk_page = None
        else:
            combined = (tail + '\n' + line).strip() if tail else line
            current = combined if len(combined) <= size else line
            chunk_page = current_page

    flush()
    return results


def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Backward-compatible wrapper returning chunk strings only."""
    return [chunk for chunk, _ in chunk_text_with_meta(text, size=size, overlap=overlap)]
