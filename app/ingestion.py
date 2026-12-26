from pathlib import Path
from io import BytesIO
import zipfile
import pymupdf as fitz
from docx import Document
import trafilatura
from .config import MAX_ZIP_FILES, MAX_ZIP_UNCOMPRESSED_MB

ALLOWED = {'.pdf', '.docx', '.txt', '.md'}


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


def chunk_text(text, size=220, overlap=40):
    # Character-based, paragraph-aware chunking. Preserves page/heading markers in text.
    paragraphs = [p.strip() for p in text.splitlines() if p.strip()]
    chunks, current = [], ''
    for para in paragraphs:
        candidate = (current + '\n' + para).strip()
        if len(candidate) <= size:
            current = candidate
        else:
            if current: chunks.append(current)
            if len(para) > size:
                start = 0
                while start < len(para):
                    piece = para[start:start+size]
                    if piece.strip(): chunks.append(piece)
                    if start + size >= len(para): break
                    start += size - overlap
                current = ''
            else:
                tail = current[-overlap:] if current else ''
                current = (tail + '\n' + para).strip()
    if current: chunks.append(current)
    return chunks
