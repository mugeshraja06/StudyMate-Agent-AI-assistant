import json
import multiprocessing
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from app import lifecycle


def _hold_operation_in_child(ready, release):
    with lifecycle.application_operation('chat', 'child-student'):
        ready.set()
        release.wait(timeout=8)


class ApplicationOperationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.patches = [
            patch.object(lifecycle, 'ROOT', root),
            patch.object(lifecycle, 'STATE', root / 'state'),
            patch.object(lifecycle, 'ACTIVITY_FILE', root / 'state' / 'last_activity.txt'),
            patch.object(lifecycle, 'OLLAMA_OWNER_FILE', root / 'state' / 'ollama-owned.json'),
            patch.object(lifecycle, 'OPERATIONS_DIR', root / 'state' / 'active_operations'),
            patch.object(lifecycle, 'OPERATION_LOCK', root / 'state' / 'operation.lock'),
            patch.object(lifecycle, 'OPERATION_GUARD', root / 'state' / 'operation.guard'),
        ]
        for item in self.patches:
            item.start()

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        self.temp.cleanup()

    def test_active_operation_visible_and_released(self):
        with lifecycle.application_operation('chat', 'student-a'):
            active = lifecycle.get_active_operation()
            self.assertEqual(active['operation'], 'chat')
            self.assertEqual(active['student_id'], 'student-a')
        self.assertIsNone(lifecycle.get_active_operation())

    def test_nested_operations_reuse_outer_lease(self):
        with lifecycle.application_operation('indexing', 'student-a'):
            with lifecycle.application_operation('model-work', 'student-a'):
                self.assertEqual(lifecycle.get_active_operation()['operation'], 'indexing')
        self.assertIsNone(lifecycle.get_active_operation())

    def test_lock_released_when_operation_raises(self):
        with self.assertRaisesRegex(ValueError, 'test failure'):
            with lifecycle.application_operation('indexing'):
                raise ValueError('test failure')
        self.assertIsNone(lifecycle.get_active_operation())
        with lifecycle.application_operation('chat'):
            self.assertEqual(lifecycle.get_active_operation()['operation'], 'chat')

    def test_second_thread_cannot_enter_active_operation(self):
        entered = threading.Event()
        release = threading.Event()

        def owner():
            with lifecycle.application_operation('chat'):
                entered.set()
                release.wait(timeout=5)

        thread = threading.Thread(target=owner)
        thread.start()
        self.assertTrue(entered.wait(timeout=3))
        try:
            with self.assertRaisesRegex(RuntimeError, 'busy with chat'):
                with lifecycle.application_operation('indexing'):
                    self.fail('competing operation must not enter')
        finally:
            release.set()
            thread.join(timeout=5)
        self.assertFalse(thread.is_alive())
        self.assertIsNone(lifecycle.get_active_operation())


    @unittest.skipUnless(os.name == 'posix', 'fork-based cross-process test runs on POSIX')
    def test_separate_process_cannot_enter_active_operation(self):
        ctx = multiprocessing.get_context('fork')
        ready = ctx.Event()
        release = ctx.Event()
        process = ctx.Process(target=_hold_operation_in_child, args=(ready, release))
        process.start()
        self.assertTrue(ready.wait(timeout=4))
        try:
            self.assertEqual(lifecycle.get_active_operation()['operation'], 'chat')
            with self.assertRaisesRegex(RuntimeError, 'busy with chat'):
                with lifecycle.application_operation('indexing'):
                    self.fail('another process owns the operation mutex')
        finally:
            release.set()
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()
                process.join(timeout=2)
        self.assertEqual(process.exitcode, 0)
        self.assertIsNone(lifecycle.get_active_operation())

    def test_stale_metadata_does_not_block_when_mutex_is_free(self):
        lifecycle._ensure_dirs()
        lifecycle.OPERATION_LOCK.write_text(json.dumps({'operation': 'stale', 'pid': -1}), encoding='utf-8')
        self.assertIsNone(lifecycle.get_active_operation())
        with lifecycle.application_operation('chat'):
            self.assertEqual(lifecycle.get_active_operation()['operation'], 'chat')


if __name__ == '__main__':
    unittest.main()
