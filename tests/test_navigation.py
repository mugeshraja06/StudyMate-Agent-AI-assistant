import unittest

from app.navigation import disabled_navigation_pages


class NavigationPermissionTests(unittest.TestCase):
    def test_idle_enables_all_pages(self):
        self.assertEqual(disabled_navigation_pages(None), set())

    def test_chat_locks_add_and_materials(self):
        self.assertEqual(disabled_navigation_pages('chat'), {'Add study material', 'My materials'})

    def test_indexing_locks_chat_but_keeps_materials_readable(self):
        self.assertEqual(disabled_navigation_pages('indexing'), {'Chat'})

    def test_deleting_and_clearing_keep_materials_page_available(self):
        for operation in ('deleting', 'clearing'):
            with self.subTest(operation=operation):
                self.assertEqual(disabled_navigation_pages(operation), {'Chat', 'Add study material'})

    def test_unknown_or_starting_operation_fails_closed(self):
        expected = {'Chat', 'Add study material', 'My materials'}
        self.assertEqual(disabled_navigation_pages('unknown'), expected)
        self.assertEqual(disabled_navigation_pages('starting'), expected)


if __name__ == '__main__':
    unittest.main()
