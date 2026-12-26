import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import database


class ClearChatTests(unittest.TestCase):
    def test_clear_chats_deletes_only_target_student(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test.db"
            with patch.object(database, "DB_PATH", db_path):
                database.init_db()
                with database.connect() as con:
                    con.execute(
                        "INSERT INTO students(id,name,department,pin_salt,pin_hash) VALUES(?,?,?,?,?)",
                        ("s1", "One", "CS", "00", "hash")
                    )
                    con.execute(
                        "INSERT INTO students(id,name,department,pin_salt,pin_hash) VALUES(?,?,?,?,?)",
                        ("s2", "Two", "CS", "00", "hash")
                    )
                    con.execute(
                        "INSERT INTO chats(student_id,question,answer) VALUES(?,?,?)",
                        ("s1", "Q1", "A1")
                    )
                    con.execute(
                        "INSERT INTO chats(student_id,question,answer) VALUES(?,?,?)",
                        ("s2", "Q2", "A2")
                    )
                database.clear_chats("s1")
                self.assertEqual(database.get_chats("s1"), [])
                self.assertEqual(len(database.get_chats("s2")), 1)


if __name__ == "__main__":
    unittest.main()
