"""Pure retrieval helpers shared by the RAG pipeline and unit tests."""
import re
from difflib import SequenceMatcher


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
