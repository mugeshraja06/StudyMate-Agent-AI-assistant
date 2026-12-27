import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import config, database, lifecycle
from app.ingestion import chunk_text, chunk_text_with_meta
from app.retrieval import (
    build_fts_query,
    format_citation_label,
    reciprocal_rank_fusion,
    trim_chat_history,
)


class ChunkingAndPageMetadataTests(unittest.TestCase):
    def test_pdf_page_markers_produce_accurate_page_metadata(self):
        sample = (
            '[Page 1]\nFirst page intro sentence. Another line on page one.\n\n'
            '[Page 2]\nSecond page concept explanation. More details on page two.'
        )
        chunks = chunk_text_with_meta(sample, size=650, overlap=100)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0][1], {'page': 1})
        self.assertEqual(chunks[1][1], {'page': 2})
        self.assertNotIn('[Page 1]', chunks[0][0])
        self.assertIn('First page intro', chunks[0][0])

    def test_non_pdf_text_omits_page_metadata(self):
        sample = 'Paragraph one about operating systems. ' * 20
        chunks = chunk_text_with_meta(sample, size=200, overlap=40)
        self.assertGreater(len(chunks), 1)
        for text, meta in chunks:
            self.assertEqual(meta, {})
            self.assertLessEqual(len(text), 200)

    def test_chunk_text_wrapper_returns_strings(self):
        chunks = chunk_text('[Page 3]\nHello world sentence.', size=100, overlap=20)
        self.assertEqual(chunks, ['Hello world sentence.'])


class HybridRetrievalAndHistoryTests(unittest.TestCase):
    def test_build_fts_query_strips_syntax_and_stopwords(self):
        q = build_fts_query('What is "virtual memory" in C++ & OS?')
        self.assertIn('"virtual"', q)
        self.assertIn('"memory"', q)
        self.assertIn('"os"', q)
        self.assertNotIn('"what"', q)
        self.assertEqual(build_fts_query('???'), '')

    def test_rrf_boosts_chunks_found_by_both_dense_and_bm25(self):
        dense = [
            {'chunk': 0, 'page': 1, 'filename': 'a.pdf', 'content': 'd0', 'distance': 0.25},
            {'chunk': 2, 'page': 2, 'filename': 'a.pdf', 'content': 'd2', 'distance': 0.30},
        ]
        fts = [
            {'chunk': 2, 'page': 2, 'filename': 'a.pdf', 'content': 'd2', 'bm25_rank': -3.1},
            {'chunk': 5, 'page': 4, 'filename': 'a.pdf', 'content': 'd5', 'bm25_rank': -1.0},
        ]
        fused = reciprocal_rank_fusion(dense, fts, limit=3)
        self.assertEqual(fused[0]['chunk'], 2)
        self.assertTrue(fused[0]['bm25_hit'])
        self.assertEqual(fused[0]['distance'], 0.30)
        self.assertEqual(len(fused), 3)

    def test_trim_chat_history_caps_turns_and_chars(self):
        turns = [
            {'question': f'Q{i}', 'answer': 'A' * 600}
            for i in range(5)
        ]
        messages = trim_chat_history(turns, max_turns=3, max_chars=1300)
        # Only the newest 2 turns fit under 1300 chars (2 * 602 = 1204 <= 1300).
        self.assertEqual(len(messages), 4)
        self.assertEqual(messages[0]['content'], 'Q3')
        self.assertEqual(messages[2]['content'], 'Q4')

    def test_format_citation_label_with_and_without_page(self):
        with_page = format_citation_label('notes.pdf', 12, page=4, distance=0.2345, bm25_hit=True)
        self.assertIn('Page 4', with_page)
        self.assertIn('chunk 12', with_page)
        self.assertIn('keyword match', with_page)

        without_page = format_citation_label('notes.docx', 3, page=None, distance=0.41)
        self.assertNotIn('Page', without_page)
        self.assertIn('chunk 3', without_page)


class DatabaseEnhancementsTests(unittest.TestCase):
    def test_fts_search_scoped_history_and_sources_persistence(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / 'test.db'
            with patch.object(database, 'DB_PATH', db_path):
                database.init_db()
                database.add_document('s1', 'os.pdf', 'os.pdf', 2, 'hash1', 'docA')
                database.add_document('s1', 'db.pdf', 'db.pdf', 1, 'hash2', 'docB')
                database.index_document_fts(
                    's1', 'docA', 'os.pdf',
                    [
                        ('Paging maps virtual addresses to physical frames.', {'page': 1}),
                        ('Deadlock requires mutual exclusion and circular wait.', {'page': 2}),
                    ],
                )
                database.index_document_fts(
                    's1', 'docB', 'db.pdf',
                    [('Normalization removes transitive dependency anomalies.', {'page': 5})],
                )

                self.assertTrue(database.doc_has_fts('s1', 'docA'))
                self.assertFalse(database.doc_has_fts('s1', 'legacy_doc'))

                hits = database.search_chunks_fts('s1', 'docA', build_fts_query('deadlock circular'), limit=4)
                self.assertEqual(len(hits), 1)
                self.assertEqual(hits[0]['page'], 2)
                self.assertEqual(hits[0]['chunk'], 1)

                # Scoped chat history & sources persistence.
                sources = [{'filename': 'os.pdf', 'chunk': 2, 'page': 2, 'excerpt': 'Deadlock requires...'}]
                database.save_chat('s1', 'What is deadlock?', 'Circular wait.', doc_id='docA', sources=sources)
                database.save_chat('s1', 'What is 3NF?', 'No transitive deps.', doc_id='docB', sources=[])

                doc_a_hist = database.get_recent_history('s1', 'docA', limit=3)
                self.assertEqual(len(doc_a_hist), 1)
                self.assertEqual(doc_a_hist[0]['question'], 'What is deadlock?')

                chats = database.get_chats('s1')
                self.assertEqual(chats[0]['sources'][0]['page'], 2)
                self.assertEqual(chats[0]['sources'][0]['excerpt'], 'Deadlock requires...')

                # Deleting document cleans up FTS rows too.
                docs = database.get_documents('s1')
                doc_a_row = next(d for d in docs if d['vector_doc_id'] == 'docA')
                database.delete_document('s1', doc_a_row['id'])
                self.assertFalse(database.doc_has_fts('s1', 'docA'))
                self.assertTrue(database.doc_has_fts('s1', 'docB'))


class ConfigTuningTests(unittest.TestCase):
    def test_lite_i3_config_values(self):
        self.assertEqual(config.LLM_CONTEXT, 2560)
        self.assertEqual(config.OLLAMA_KEEP_ALIVE, '10m')
        self.assertEqual(lifecycle.IDLE_SECONDS, 600)


if __name__ == '__main__':
    unittest.main()
