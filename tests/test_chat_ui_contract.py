from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
APP_SOURCE = (ROOT / 'app' / 'app.py').read_text(encoding='utf-8')
RAG_SOURCE = (ROOT / 'app' / 'rag.py').read_text(encoding='utf-8')


def _compact(text):
    return re.sub(r'\s+', ' ', text)


class ChatUIContractTests(unittest.TestCase):
    def setUp(self):
        self.chat_section = APP_SOURCE.split("elif page=='Chat':", 1)[1].split("elif page=='My materials':", 1)[0]

    def test_transcript_container_is_declared_before_sticky_composer(self):
        self.assertLess(self.chat_section.index('transcript = st.container()'), self.chat_section.index("key='studymate_composer'"))

    def test_new_streamed_turn_is_rendered_inside_earlier_transcript(self):
        self.assertIn('with transcript:', self.chat_section)
        self.assertIn('for piece, meta in ask_stream(', self.chat_section)
        self.assertIn('st.text_input(', self.chat_section)
        self.assertIn('position: fixed', self.chat_section)
        self.assertLess(self.chat_section.index('transcript = st.container()'), self.chat_section.index('for piece, meta in ask_stream('))

    def test_selector_is_sticky_and_retained_outside_clearable_form(self):
        composer = self.chat_section.split("with st.container(key='studymate_composer'):", 1)[1]
        composer_compact = _compact(composer)
        self.assertLess(
            composer_compact.index('selected_value = st.selectbox('),
            composer_compact.index("with st.form( 'chat_question_form', clear_on_submit=True ):"),
        )
        self.assertIn('position: fixed', self.chat_section)
        self.assertIn("key='selected_vector_doc_id'", composer)

    def test_navigation_uses_one_second_fragment_refresh(self):
        self.assertGreaterEqual(APP_SOURCE.count('@st.fragment(run_every="1s")'), 2)
        self.assertIn('def render_page_content():', APP_SOURCE)
        self.assertIn('active_operation = get_active_operation()', APP_SOURCE)
        self.assertIn('latest = get_active_operation()', APP_SOURCE)

    def test_chat_and_indexing_ui_handles_lock_contention(self):
        self.assertIn("application_operation(operation='indexing'", APP_SOURCE)
        self.assertIn('except RuntimeError as e:', APP_SOURCE)
        self.assertIn('except RuntimeError as e:', self.chat_section)

    def test_rag_uses_chat_operation_lease_and_selected_document_filter(self):
        rag_compact = _compact(RAG_SOURCE)
        self.assertIn("application_operation( operation='chat', student_id=student_id )", rag_compact)
        self.assertIn("where={'doc_id': selected_doc_id}", RAG_SOURCE)
        self.assertIn("{'role': 'system', 'content': system_prompt}", RAG_SOURCE)
        self.assertIn('is_document_overview_question(cleaned_question)', RAG_SOURCE)
        self.assertIn('OVERVIEW_TOP_K', RAG_SOURCE)
        self.assertIn('keep_alive=OLLAMA_KEEP_ALIVE', RAG_SOURCE)
        self.assertIn('reciprocal_rank_fusion(', RAG_SOURCE)

    def test_material_mutations_remain_disabled_during_any_operation(self):
        materials = APP_SOURCE.split("elif page=='My materials':", 1)[1]
        self.assertGreaterEqual(materials.count('active_operation is not None'), 3)


if __name__ == '__main__':
    unittest.main()
