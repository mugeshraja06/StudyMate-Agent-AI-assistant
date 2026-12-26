import sqlite3, hashlib, secrets
from pathlib import Path
from .config import DB_PATH


def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con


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
        con.execute('UPDATE chats SET question_at=COALESCE(question_at,created_at), answer_at=COALESCE(answer_at,created_at)')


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
    with connect() as con: con.execute('DELETE FROM documents WHERE student_id=? AND id=?',(student_id,document_id))

def clear_documents(student_id):
    with connect() as con: con.execute('DELETE FROM documents WHERE student_id=?',(student_id,))

def save_chat(student_id, question, answer, question_at=None, answer_at=None):
    with connect() as con:
        con.execute('INSERT INTO chats(student_id,question,answer,question_at,answer_at) VALUES(?,?,?,?,?)',(student_id,question,answer,question_at,answer_at))


def get_chats(student_id, limit=30):
    with connect() as con:
        return [dict(r) for r in con.execute('SELECT question,answer,created_at,question_at,answer_at FROM chats WHERE student_id=? ORDER BY id DESC LIMIT ?', (student_id, limit))][::-1]


def clear_chats(student_id):
    """Delete only this student's chat history; preserve accounts and materials."""
    with connect() as con:
        con.execute('DELETE FROM chats WHERE student_id=?', (student_id,))
