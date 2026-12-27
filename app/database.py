import sqlite3, hashlib, json, secrets
from contextlib import contextmanager
from pathlib import Path
from .config import DB_PATH


@contextmanager
def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    try:
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()


def init_db():
    with connect() as con:
        con.execute('''CREATE TABLE IF NOT EXISTS students (
            id TEXT PRIMARY KEY, name TEXT NOT NULL, department TEXT NOT NULL,
            pin_salt TEXT NOT NULL, pin_hash TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP)''')
        con.execute('''CREATE TABLE IF NOT EXISTS documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT, student_id TEXT NOT NULL,
            filename TEXT NOT NULL, source TEXT NOT NULL, chunks INTEGER NOT NULL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP)''')
        con.execute('''CREATE TABLE IF NOT EXISTS chats (
            id INTEGER PRIMARY KEY AUTOINCREMENT, student_id TEXT NOT NULL,
            question TEXT NOT NULL, answer TEXT NOT NULL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP)''')

        dc = {r[1] for r in con.execute('PRAGMA table_info(documents)')}
        if 'content_hash' not in dc: con.execute('ALTER TABLE documents ADD COLUMN content_hash TEXT')
        if 'vector_doc_id' not in dc: con.execute('ALTER TABLE documents ADD COLUMN vector_doc_id TEXT')
        cc = {r[1] for r in con.execute('PRAGMA table_info(chats)')}
        if 'question_at' not in cc: con.execute('ALTER TABLE chats ADD COLUMN question_at TEXT')
        if 'answer_at' not in cc: con.execute('ALTER TABLE chats ADD COLUMN answer_at TEXT')
        if 'doc_id' not in cc: con.execute('ALTER TABLE chats ADD COLUMN doc_id TEXT')
        if 'sources_json' not in cc: con.execute('ALTER TABLE chats ADD COLUMN sources_json TEXT')
        con.execute('UPDATE chats SET question_at=COALESCE(question_at,created_at), answer_at=COALESCE(answer_at,created_at)')
        con.execute('''CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts USING fts5(
            student_id UNINDEXED,
            doc_id UNINDEXED,
            chunk UNINDEXED,
            page UNINDEXED,
            filename UNINDEXED,
            content,
            tokenize = 'porter unicode61'
        )''')


def _pin_hash(pin, salt):
    return hashlib.pbkdf2_hmac('sha256', pin.encode(), bytes.fromhex(salt), 240_000).hex()


def create_student(name, department, pin):
    sid = secrets.token_hex(12)
    salt = secrets.token_hex(16)
    with connect() as con:
        con.execute('INSERT INTO students(id,name,department,pin_salt,pin_hash) VALUES(?,?,?,?,?)',
                    (sid, name.strip(), department.strip(), salt, _pin_hash(pin, salt)))
    return sid


def authenticate(name, pin):
    with connect() as con:
        row = con.execute('SELECT * FROM students WHERE lower(name)=lower(?) ORDER BY created_at DESC',
                          (name.strip(),)).fetchall()
    for student in row:
        if secrets.compare_digest(student['pin_hash'], _pin_hash(pin, student['pin_salt'])):
            return dict(student)
    return None


def list_students():
    with connect() as con:
        return [dict(r) for r in con.execute('SELECT id,name,department FROM students ORDER BY name')]


def add_document(student_id, filename, source, chunks, content_hash=None, vector_doc_id=None):
    with connect() as con:
        cur=con.execute('INSERT INTO documents(student_id,filename,source,chunks,content_hash,vector_doc_id) VALUES(?,?,?,?,?,?)',(student_id,filename,source,chunks,content_hash,vector_doc_id))
        return cur.lastrowid


def get_documents(student_id):
    with connect() as con:
        return [dict(r) for r in con.execute('SELECT id,filename,source,chunks,created_at,content_hash,vector_doc_id FROM documents WHERE student_id=? ORDER BY id DESC', (student_id,))]


def delete_document(student_id, document_id):
    with connect() as con:
        row = con.execute(
            'SELECT vector_doc_id FROM documents WHERE student_id=? AND id=?',
            (student_id, document_id),
        ).fetchone()
        if row and row['vector_doc_id']:
            con.execute(
                'DELETE FROM chunk_fts WHERE student_id=? AND doc_id=?',
                (student_id, row['vector_doc_id']),
            )
        con.execute('DELETE FROM documents WHERE student_id=? AND id=?', (student_id, document_id))


def clear_documents(student_id):
    with connect() as con:
        con.execute('DELETE FROM chunk_fts WHERE student_id=?', (student_id,))
        con.execute('DELETE FROM documents WHERE student_id=?', (student_id,))


def index_document_fts(student_id, doc_id, filename, chunks_with_meta):
    """Store chunk text in SQLite FTS5 for lightweight offline BM25 hybrid search."""
    rows = [
        (
            student_id,
            doc_id,
            idx,
            meta.get('page'),
            filename,
            chunk_text,
        )
        for idx, (chunk_text, meta) in enumerate(chunks_with_meta)
    ]
    with connect() as con:
        con.execute('DELETE FROM chunk_fts WHERE student_id=? AND doc_id=?', (student_id, doc_id))
        if rows:
            con.executemany(
                'INSERT INTO chunk_fts(student_id,doc_id,chunk,page,filename,content) VALUES(?,?,?,?,?,?)',
                rows,
            )


def doc_has_fts(student_id, doc_id):
    with connect() as con:
        row = con.execute(
            'SELECT 1 FROM chunk_fts WHERE student_id=? AND doc_id=? LIMIT 1',
            (student_id, doc_id),
        ).fetchone()
    return row is not None


def search_chunks_fts(student_id, doc_id, fts_query, limit=8):
    """Search one student-owned document's chunks using SQLite FTS5 BM25 ranking."""
    if not fts_query:
        return []
    try:
        with connect() as con:
            rows = con.execute(
                '''SELECT chunk, page, filename, content, bm25(chunk_fts) AS rank
                   FROM chunk_fts
                   WHERE chunk_fts MATCH ? AND student_id = ? AND doc_id = ?
                   ORDER BY rank
                   LIMIT ?''',
                (fts_query, student_id, doc_id, int(limit)),
            ).fetchall()
    except sqlite3.OperationalError:
        return []
    return [
        {
            'chunk': int(r['chunk']),
            'page': int(r['page']) if r['page'] is not None else None,
            'filename': r['filename'],
            'content': r['content'],
            'bm25_rank': float(r['rank']),
        }
        for r in rows
    ]


def delete_document_fts(student_id, doc_id):
    with connect() as con:
        con.execute('DELETE FROM chunk_fts WHERE student_id=? AND doc_id=?', (student_id, doc_id))


def clear_student_fts(student_id):
    with connect() as con:
        con.execute('DELETE FROM chunk_fts WHERE student_id=?', (student_id,))


def _deserialize_sources(raw):
    if not raw:
        return []
    try:
        data = json.loads(raw)
        return data if isinstance(data, list) else []
    except (ValueError, TypeError, json.JSONDecodeError):
        return []


def save_chat(student_id, question, answer, question_at=None, answer_at=None, doc_id=None, sources=None):
    sources_json = json.dumps(sources) if sources else None
    with connect() as con:
        con.execute(
            'INSERT INTO chats(student_id,question,answer,question_at,answer_at,doc_id,sources_json) VALUES(?,?,?,?,?,?,?)',
            (student_id, question, answer, question_at, answer_at, doc_id, sources_json),
        )


def get_chats(student_id, limit=30):
    with connect() as con:
        rows = con.execute(
            'SELECT id,question,answer,created_at,question_at,answer_at,doc_id,sources_json '
            'FROM chats WHERE student_id=? ORDER BY id DESC LIMIT ?',
            (student_id, limit),
        ).fetchall()[::-1]
    result = []
    for r in rows:
        item = dict(r)
        item['sources'] = _deserialize_sources(item.pop('sources_json', None))
        result.append(item)
    return result


def get_recent_history(student_id, doc_id, limit=3):
    """Fetch recent Q/A pairs strictly scoped to the same student and doc/mode."""
    with connect() as con:
        rows = con.execute(
            'SELECT question,answer FROM chats '
            'WHERE student_id=? AND doc_id=? '
            'ORDER BY id DESC LIMIT ?',
            (student_id, doc_id, int(limit)),
        ).fetchall()[::-1]
    return [dict(r) for r in rows]


def clear_chats(student_id):
    """Delete only this student's chat history; preserve accounts and materials."""
    with connect() as con:
        con.execute('DELETE FROM chats WHERE student_id=?', (student_id,))
