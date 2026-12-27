"""Pure retrieval helpers shared by the RAG pipeline and unit tests."""
import re
from difflib import SequenceMatcher

_STOP_WORDS = {
    'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'can', 'do', 'does',
    'explain', 'for', 'from', 'give', 'how', 'in', 'is', 'it', 'me', 'of',
    'on', 'or', 'tell', 'that', 'the', 'this', 'to', 'what', 'when', 'where',
    'which', 'who', 'why', 'with', 'about', 'into', 'than', 'then', 'their',
    'there', 'these', 'those', 'was', 'were', 'will', 'would', 'should',
}


def is_document_overview_question(question):
    """Recognize broad requests, including common misspellings of document."""
    normalized = re.sub(r'[^a-z0-9 ]', ' ', question.lower())
    words = normalized.split()
    if not words:
        return False
    intent = any(word in {'explain', 'summarize', 'summary', 'overview', 'describe'} for word in words)
    targets = ('document', 'documents', 'material', 'materials', 'notes', 'file', 'content')
    target_found = any(
        word in targets or any(SequenceMatcher(None, word, target).ratio() >= 0.78 for target in targets)
        for word in words
    )
    return intent and target_found


def representative_chunks(documents, metadatas, limit):
    """Choose evenly distributed chunks, ordered by their stored chunk number."""
    pairs = sorted(
        zip(documents or [], metadatas or []),
        key=lambda pair: int(pair[1].get('chunk', 0)),
    )
    if len(pairs) <= limit:
        return pairs
    if limit <= 1:
        return [pairs[0]]
    indices = sorted({round(i * (len(pairs) - 1) / (limit - 1)) for i in range(limit)})
    return [pairs[index] for index in indices]


def representative_chunk_indices(total_chunks, limit):
    """Return deterministic, evenly spaced chunk offsets without loading the full document."""
    total_chunks = max(0, int(total_chunks))
    limit = max(1, int(limit))
    if total_chunks <= limit:
        return list(range(total_chunks))
    if limit == 1:
        return [0]
    return sorted({round(i * (total_chunks - 1) / (limit - 1)) for i in range(limit)})


def build_fts_query(question):
    """Build a safe SQLite FTS5 OR query from user text without syntax errors."""
    tokens = re.findall(r'[A-Za-z0-9]+', (question or '').lower())
    filtered = [t for t in tokens if len(t) >= 2 and t not in _STOP_WORDS]
    if not filtered:
        filtered = [t for t in tokens if len(t) >= 2]
    # Preserve order while deduplicating, capped for fast i3 queries.
    unique = list(dict.fromkeys(filtered))[:12]
    if not unique:
        return ''
    return ' OR '.join(f'"{tok}"' for tok in unique)


def reciprocal_rank_fusion(dense_items, fts_items, limit, k=60):
    """Fuse dense vector hits and FTS5 BM25 hits using Reciprocal Rank Fusion.

    Each item dict is keyed by integer ``chunk``. Preserves metadata such as
    ``page``, ``content``, ``filename``, ``distance``, and ``bm25_hit``.
    """
    fused = {}
    scores = {}

    for rank, item in enumerate(dense_items or [], start=1):
        cid = int(item['chunk'])
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
        entry = fused.setdefault(cid, dict(item))
        entry.setdefault('bm25_hit', False)
        if entry.get('distance') is None and item.get('distance') is not None:
            entry['distance'] = item['distance']
        if entry.get('page') is None and item.get('page') is not None:
            entry['page'] = item['page']

    for rank, item in enumerate(fts_items or [], start=1):
        cid = int(item['chunk'])
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
        if cid in fused:
            fused[cid]['bm25_hit'] = True
            if fused[cid].get('page') is None and item.get('page') is not None:
                fused[cid]['page'] = item['page']
        else:
            entry = dict(item)
            entry['bm25_hit'] = True
            entry.setdefault('distance', None)
            fused[cid] = entry

    ordered = sorted(fused.items(), key=lambda pair: (-scores[pair[0]], pair[0]))
    results = []
    for cid, entry in ordered[:max(1, int(limit))]:
        entry['rrf_score'] = round(scores[cid], 4)
        results.append(entry)
    return results


def trim_chat_history(turns, max_turns=3, max_chars=1400):
    """Convert recent (question, answer) dicts to capped chat messages.

    Trims oldest turns first so total character length stays within the
    8 GB / i3 context budget.
    """
    if not turns or max_turns <= 0 or max_chars <= 0:
        return []
    selected = []
    used = 0
    for turn in reversed(turns[-max_turns:]):
        q = (turn.get('question') or '').strip()
        a = (turn.get('answer') or '').strip()
        if not q or not a:
            continue
        cost = len(q) + len(a)
        if selected and used + cost > max_chars:
            break
        if not selected and cost > max_chars:
            # Keep a clipped version of the single most recent turn so follow-ups still work.
            a_budget = max(80, max_chars - min(len(q), max_chars // 3))
            q_clipped = q[:max_chars // 3]
            a_clipped = a[:a_budget]
            selected.append((q_clipped, a_clipped))
            break
        selected.append((q, a))
        used += cost
    selected.reverse()
    messages = []
    for q, a in selected:
        messages.append({'role': 'user', 'content': q})
        messages.append({'role': 'assistant', 'content': a})
    return messages


def format_citation_label(filename, chunk_number, page=None, distance=None, bm25_hit=False):
    """Format a concise, honest citation label (page number only when truly known)."""
    parts = [str(filename)]
    if page is not None:
        parts.append(f'Page {int(page)}')
    parts.append(f'chunk {int(chunk_number)}')
    if distance is not None:
        parts.append(f'dist {float(distance):.3f}')
    if bm25_hit:
        parts.append('keyword match')
    return ' · '.join(parts)
