import unittest

from app.retrieval import is_document_overview_question, representative_chunks, representative_chunk_indices


class RetrievalStrategyTests(unittest.TestCase):
    def test_detects_document_overview_requests(self):
        self.assertTrue(is_document_overview_question('Explain the documents'))
        self.assertTrue(is_document_overview_question('explain the dcoumnts'))
        self.assertTrue(is_document_overview_question('Give me an overview of this material'))

    def test_specific_concept_question_is_not_overview(self):
        self.assertFalse(is_document_overview_question('Explain serverless cloud'))

    def test_representative_chunks_cover_beginning_middle_and_end(self):
        docs = [f'chunk-{i}' for i in range(20)]
        metas = [{'chunk': i} for i in range(20)]
        selected = representative_chunks(docs, metas, 8)
        self.assertEqual(len(selected), 8)
        self.assertEqual(selected[0][0], 'chunk-0')
        self.assertEqual(selected[-1][0], 'chunk-19')
        self.assertTrue(any(8 <= int(item[0].split('-')[1]) <= 11 for item in selected))

    def test_overview_sampling_fetches_only_representative_offsets(self):
        self.assertEqual(representative_chunk_indices(20, 8)[0], 0)
        self.assertEqual(representative_chunk_indices(20, 8)[-1], 19)
        self.assertEqual(len(representative_chunk_indices(20, 8)), 8)
        self.assertEqual(representative_chunk_indices(3, 8), [0, 1, 2])
        self.assertEqual(representative_chunk_indices(20, 1), [0])

    def test_representative_chunks_sort_by_chunk_metadata(self):
        docs = ['last', 'first', 'middle']
        metas = [{'chunk': 2}, {'chunk': 0}, {'chunk': 1}]
        selected = representative_chunks(docs, metas, 8)
        self.assertEqual([item[0] for item in selected], ['first', 'middle', 'last'])


if __name__ == '__main__':
    unittest.main()
