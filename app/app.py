import sys, hashlib, uuid, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import streamlit as st
from app.database import init_db, create_student, authenticate, list_students, add_document, get_documents, delete_document, clear_documents, save_chat, get_chats, get_recent_history, clear_chats
from app.ingestion import read_file, read_zip, read_url
from app.rag import index_document, ask_stream, delete_document_vectors, clear_student_vectors
from app.config import MAX_UPLOAD_MB, MODEL_NAME, MAX_HISTORY_TURNS
from app.lifecycle import touch_activity, application_operation, get_active_operation
from app.navigation import PAGE_LABELS, disabled_navigation_pages
from app.retrieval import format_citation_label

GENERAL_DOC_ID = '__general__'

FOLLOWUP_PROMPTS = (
    ('Explain simpler', 'Explain your previous answer in simpler terms for a beginner.', ':material/lightbulb:'),
    ('Give an example', 'Give a clear, simple example illustrating your previous answer.', ':material/code:'),
    ('5-mark version', 'Rewrite your previous answer as a structured 5-mark exam answer with headings and numbered points.', ':material/edit_note:'),
)


def _render_sources_expander(sources):
    if not sources:
        return
    with st.expander('Retrieved sources (selected material only)'):
        for src in sources:
            label = format_citation_label(
                src.get('filename', 'document'),
                src.get('chunk', 0),
                page=src.get('page'),
                distance=src.get('distance'),
                bm25_hit=bool(src.get('bm25_hit', False)),
            )
            excerpt = (src.get('excerpt') or '').strip()
            if excerpt:
                with st.container(border=True):
                    st.markdown(f'**{label}**')
                    st.caption(excerpt)
            else:
                st.write(f'- {label}')

st.set_page_config(page_title='AI StudyMate', page_icon='📚', layout='wide')
init_db()
st.title('AI StudyMate')
st.caption('Local-first study assistant · Your study files stay on this computer')
if 'student' not in st.session_state: st.session_state.student = None
if not st.session_state.student:
    login_tab, register_tab = st.tabs(['Sign in', 'Create student profile'])
    with login_tab:
        with st.form('login'):
            name=st.text_input('Student name'); pin=st.text_input('PIN',type='password',max_chars=12)
            go=st.form_submit_button('Sign in',use_container_width=True)
        if go:
            student=authenticate(name,pin)
            if student: st.session_state.student=student; st.rerun()
            else: st.error('Name or PIN is incorrect.')
    with register_tab:
        with st.form('register'):
            name=st.text_input('Student name',key='new_name'); dept=st.text_input('Department',placeholder='Computer Science')
            pin=st.text_input('Create PIN (minimum 4 characters)',type='password',key='new_pin'); pin2=st.text_input('Confirm PIN',type='password')
            create=st.form_submit_button('Create profile',use_container_width=True)
        if create:
            if not name.strip() or not dept.strip(): st.error('Enter your name and department.')
            elif len(pin)<4: st.error('PIN must contain at least 4 characters.')
            elif pin!=pin2: st.error('PINs do not match.')
            else: st.session_state.student={'id':create_student(name,dept,pin),'name':name.strip(),'department':dept.strip()}; st.rerun()
    st.stop()

student=st.session_state.student
touch_activity()
# Navigation is refreshed independently so another browser session's operation
# lease is reflected without requiring a full-page rerun.
if 'page' not in st.session_state:
    st.session_state.page = 'Chat'
st.session_state.setdefault('page', 'Chat')
st.session_state.setdefault('chat_streaming', False)
st.session_state.setdefault('chat_status', 'idle')
st.session_state.setdefault('pending_chat', None)
st.session_state.setdefault('scroll_to_bottom', False)
st.session_state.setdefault('indexing_active', False)
st.session_state.setdefault('confirm_clear_chat', False)
st.session_state.setdefault('last_incomplete_turn', None)

@st.fragment(run_every="1s")
def render_navigation():
    active_student = st.session_state.get('student')
    if not active_student:
        return
    current_page = st.session_state.setdefault('page', 'Chat')
    active = get_active_operation()
    is_streaming = bool(st.session_state.get('chat_streaming', False) or st.session_state.get('pending_chat'))
    is_indexing = bool(st.session_state.get('indexing_active', False))
    operation = (
        (active or {}).get('operation')
        or ('chat' if is_streaming else None)
        or ('indexing' if is_indexing else None)
    )
    disabled = disabled_navigation_pages(operation)
    for page_label in PAGE_LABELS:
        if st.button(
            page_label,
            key=f"nav_{page_label}",
            use_container_width=True,
            type='primary' if current_page == page_label else 'secondary',
            disabled=page_label in disabled,
        ):
            # Re-read the lease at click time; disabled state is only a UX aid.
            latest = get_active_operation()
            latest_streaming = bool(st.session_state.get('chat_streaming', False) or st.session_state.get('pending_chat'))
            latest_indexing = bool(st.session_state.get('indexing_active', False))
            latest_operation = (
                (latest or {}).get('operation')
                or ('chat' if latest_streaming else None)
                or ('indexing' if latest_indexing else None)
            )
            if page_label in disabled_navigation_pages(latest_operation):
                st.warning('That page is temporarily locked by an active operation.')
            else:
                st.session_state['page'] = page_label
                st.rerun()
    if active or is_streaming or is_indexing:
        if is_streaming:
            status_label = st.session_state.get('chat_status', 'thinking')
            label = 'Thinking · Retrieving study context' if status_label == 'thinking' else 'Generating answer'
        elif is_indexing:
            label = 'Indexing study materials'
        else:
            label = str(operation or 'operation').replace('_', ' ').title()
        st.warning(f'Busy: {label}')
    else:
        st.caption('Ready · no active operation')
    if st.button('Sign out', use_container_width=True, disabled=(active is not None or is_streaming or is_indexing)):
        st.session_state.student = None
        st.rerun()

with st.sidebar:
    st.subheader(f"Welcome, {student['name']}")
    st.caption(student['department'])
    st.caption(f'Local model: {MODEL_NAME}')
    st.markdown('**Navigation**')
    render_navigation()
    st.caption('Only one indexing, chat or library-management operation runs at a time.')

@st.fragment(run_every="1s")
def render_page_content():
    active_student = st.session_state.get('student')
    if not active_student:
        return
    active_operation = get_active_operation()
    pending_chat = st.session_state.get('pending_chat')
    is_streaming = bool(st.session_state.get('chat_streaming', False) or pending_chat)
    is_indexing = bool(st.session_state.get('indexing_active', False))
    page = st.session_state.setdefault('page', 'Chat')

    if page=='Add study material':
        st.subheader('Upload study materials')
        upload_locked = (active_operation is not None or is_streaming or is_indexing)
        files=st.file_uploader('PDF, DOCX, TXT, MD, ZIP',type=['pdf','docx','txt','md','zip'],accept_multiple_files=True,disabled=upload_locked)
        if st.button(
            'Indexing files...' if is_indexing else 'Process uploaded files',
            type='primary',
            disabled=(not files or upload_locked),
        ):
            st.session_state['indexing_active'] = True
            progress = st.progress(0)
            try:
                with st.status('Indexing study materials...', expanded=True) as status_box:
                    with application_operation(operation='indexing', student_id=active_student['id']):
                        for i,uploaded in enumerate(files):
                            try:
                                raw=uploaded.getvalue()
                                if len(raw)>MAX_UPLOAD_MB*1024*1024: raise ValueError(f'File exceeds {MAX_UPLOAD_MB} MB.')
                                items=read_zip(raw) if uploaded.name.lower().endswith('.zip') else [(uploaded.name,read_file(uploaded.name,raw))]
                                for filename,content in items:
                                    digest=hashlib.sha256(content.encode('utf-8',errors='ignore')).hexdigest()
                                    if any(d.get('content_hash')==digest for d in get_documents(active_student['id'])):
                                        status_box.write(f'Skipped duplicate: {filename}'); continue
                                    doc_id=uuid.uuid4().hex
                                    with st.spinner(f'Embedding {filename}...'):
                                        count=index_document(active_student['id'],filename,content,doc_id)
                                    if count:
                                        add_document(active_student['id'],filename,uploaded.name,count,digest,doc_id)
                                        status_box.write(f'Indexed {filename}: {count} chunks')
                                    else:
                                        status_box.write(f'No readable text found: {filename}')
                            except Exception as e:
                                status_box.write(f'{uploaded.name}: {e}')
                            progress.progress((i+1)/len(files))
                    status_box.update(label='Indexing completed', state='complete', expanded=False)
                st.success('Indexing completed. You can now use Chat.')
            except RuntimeError as e:
                st.warning(str(e))
            finally:
                st.session_state['indexing_active'] = False
        st.divider(); st.subheader('Import public website')
        with st.form('url_form'):
            url=st.text_input('Website URL',placeholder='https://example.com/lecture-notes',disabled=upload_locked)
            submit=st.form_submit_button('Import website', disabled=upload_locked)
        if submit:
            st.session_state['indexing_active'] = True
            try:
                with st.status('Importing and indexing website...', expanded=True) as status_box:
                    with application_operation(operation='indexing', student_id=active_student['id']):
                        content=read_url(url.strip())
                        digest=hashlib.sha256(content.encode()).hexdigest()
                        doc_id=uuid.uuid4().hex
                        with st.spinner('Embedding imported article...'):
                            count=index_document(active_student['id'],url.strip()[:180],content,doc_id)
                        if count:
                            add_document(active_student['id'],url.strip()[:180],url.strip(),count,digest,doc_id)
                    status_box.update(label=f'Website indexed: {count} chunks', state='complete', expanded=False)
                st.success(f'Website indexed: {count} chunks')
            except Exception as e:
                st.error(str(e))
            finally:
                st.session_state['indexing_active'] = False


    elif page=='Chat':

        header_left, header_right = st.columns([6, 1], vertical_alignment='center')
        with header_left:
            st.subheader('StudyMate Chat')
        with header_right:
            if st.button(
                'Clear Chat',
                key='clear_chat_button',
                use_container_width=True,
                disabled=(is_streaming or is_indexing or active_operation is not None),
            ):
                st.session_state['confirm_clear_chat'] = True

        chat_status = st.session_state.get('chat_status', 'idle')
        if chat_status == 'thinking':
            st.info('StudyMate is thinking · Retrieving study context...')
        elif chat_status == 'generating':
            st.info('StudyMate is generating your answer...')

        if st.session_state.get('confirm_clear_chat'):
            st.warning('Clear your conversation history? Indexed study materials and student account will remain unchanged.')
            yes_col, no_col = st.columns(2)
            with yes_col:
                if st.button('Confirm clear chat', type='primary', key='confirm_clear_chat_btn',
                             disabled=(is_streaming or is_indexing or active_operation is not None)):
                    try:
                        with application_operation(operation='clearing_chat', student_id=active_student['id']):
                            clear_chats(active_student['id'])
                        st.session_state['confirm_clear_chat'] = False
                        st.session_state['last_incomplete_turn'] = None
                        st.success('Chat history cleared.')
                        st.rerun()
                    except RuntimeError as exc:
                        st.warning(str(exc))
            with no_col:
                if st.button('Cancel', key='cancel_clear_chat_btn'):
                    st.session_state['confirm_clear_chat'] = False
                    st.rerun()

        docs = get_documents(active_student['id'])

        doc_options = {
            d['vector_doc_id']: (
                f"{d['filename']} · {d['chunks']} chunks · #{d['id']}"
            )
            for d in docs
            if d.get('vector_doc_id')
        }

        if not docs:
            st.info(
                'No indexed study materials yet. '
                'You can still ask general questions or add a study material.'
            )

        elif not doc_options:
            st.warning(
                'Your materials have no current vector index. '
                'You can still ask general questions or re-index a material.'
            )

        # --------------------------------------------------
        # CONVERSATION HISTORY
        # --------------------------------------------------

        chat_history = get_chats(active_student['id'])
        transcript = st.container()

        with transcript:

            for item in chat_history:

                with st.chat_message('user'):
                    st.markdown(item['question'])
                    st.caption(
                        f"Question · "
                        f"{item.get('question_at') or item['created_at']}"
                    )

                with st.chat_message('assistant'):
                    st.markdown(item['answer'])
                    st.caption(
                        f"Answer · "
                        f"{item.get('answer_at') or item['created_at']}"
                    )
                    if item.get('sources') and item.get('doc_id') not in (None, '', GENERAL_DOC_ID):
                        _render_sources_expander(item['sources'])

        # --------------------------------------------------
        # STABLE BOTTOM COMPOSER + GEMINI THINKING LOADER
        # --------------------------------------------------

        st.html("""
            <style>
            :root {
                --studymate-dock-left: 0px;
            }

            .stMainBlockContainer {
                padding-bottom: 13.5rem !important;
            }

            .st-key-studymate_composer {
                position: fixed !important;
                left: calc(var(--studymate-dock-left, 0px) + 16px) !important;
                right: 20px !important;
                bottom: 12px !important;
                width: auto !important;
                z-index: 990 !important;
                background: var(--background-color, #ffffff) !important;
                padding: 0.75rem 0.95rem 0.8rem !important;
                border: 1px solid rgba(128, 128, 128, 0.25) !important;
                border-radius: 20px !important;
                box-shadow: 0 8px 28px rgba(0, 0, 0, 0.14) !important;
                overflow: visible !important;
                transition: left 0.12s ease-out, opacity 0.15s ease-out !important;
            }

            .st-key-studymate_composer.studymate-composer-busy {
                opacity: 0.72 !important;
                pointer-events: none !important;
            }

            .st-key-studymate_composer [data-testid="stVerticalBlock"] {
                gap: 0.4rem !important;
            }

            .st-key-studymate_composer [data-testid="stForm"] {
                border: 1px solid rgba(128, 128, 128, 0.28) !important;
                border-radius: 16px !important;
                padding: 0.3rem 0.45rem !important;
                background: var(--secondary-background-color, #f4f6f9) !important;
            }

            .st-key-studymate_composer [data-testid="stFormSubmitButton"] button {
                border-radius: 12px !important;
                min-height: 2.5rem !important;
            }

            .studymate-thinking {
                display: inline-flex;
                align-items: center;
                gap: 0.55rem;
                padding: 0.45rem 0.75rem;
                border-radius: 999px;
                background: var(--secondary-background-color, #f1f5f9);
                font-size: 0.92rem;
                color: var(--text-color, #1e293b);
            }

            .studymate-dots span {
                display: inline-block;
                width: 6px;
                height: 6px;
                margin: 0 1.5px;
                border-radius: 50%;
                background: currentColor;
                animation: studymateBounce 1.2s infinite ease-in-out;
            }

            .studymate-dots span:nth-child(2) { animation-delay: 0.2s; }
            .studymate-dots span:nth-child(3) { animation-delay: 0.4s; }

            @keyframes studymateBounce {
                0%, 80%, 100% { transform: translateY(0); opacity: 0.35; }
                40% { transform: translateY(-4px); opacity: 1; }
            }

            @media (max-width: 768px) {
                .stMainBlockContainer {
                    padding-bottom: 14.5rem !important;
                }
                .st-key-studymate_composer {
                    left: 8px !important;
                    right: 8px !important;
                    bottom: 8px !important;
                    border-radius: 16px !important;
                }
            }
            </style>
            """)

        should_scroll_bottom = bool(st.session_state.get('scroll_to_bottom', False) or pending_chat)
        is_busy = bool(active_operation is not None or is_streaming or is_indexing)
        st.html(
            f"""
            <script>
            (function() {{
                const doc = document;
                const win = window;
                const isBusy = {str(is_busy).lower()};
                const shouldScroll = {str(should_scroll_bottom).lower()};

                const syncDockOffset = () => {{
                    const composer = doc.querySelector('.st-key-studymate_composer');
                    if (composer) {{
                        composer.classList.toggle('studymate-composer-busy', isBusy);
                    }}
                    if (win.innerWidth <= 768) {{
                        doc.documentElement.style.setProperty('--studymate-dock-left', '0px');
                        return;
                    }}
                    const sidebar = doc.querySelector('section[data-testid="stSidebar"]');
                    if (!sidebar) {{
                        doc.documentElement.style.setProperty('--studymate-dock-left', '0px');
                        return;
                    }}
                    const style = win.getComputedStyle(sidebar);
                    const rect = sidebar.getBoundingClientRect();
                    const collapsed = (
                        sidebar.getAttribute('aria-expanded') === 'false' ||
                        style.display === 'none' ||
                        style.visibility === 'hidden' ||
                        rect.width <= 48 ||
                        rect.right <= 48
                    );
                    const offset = collapsed ? 0 : Math.max(0, Math.round(rect.right));
                    doc.documentElement.style.setProperty('--studymate-dock-left', `${{offset}}px`);
                }};

                const scrollToAnchor = () => {{
                    if (!shouldScroll) return;
                    const anchor = doc.getElementById('studymate-transcript-end');
                    if (anchor) {{
                        anchor.scrollIntoView({{ block: 'end', behavior: 'auto' }});
                    }}
                    const main = doc.querySelector('section.stMain');
                    if (main) main.scrollTop = main.scrollHeight;
                    const container = doc.querySelector('[data-testid="stAppViewContainer"]');
                    if (container) container.scrollTop = container.scrollHeight;
                    win.scrollTo(0, doc.body.scrollHeight);
                }};

                const burstSync = () => {{
                    syncDockOffset();
                    scrollToAnchor();
                    win.requestAnimationFrame(() => {{
                        syncDockOffset();
                        scrollToAnchor();
                    }});
                    [60, 180, 360].forEach((ms) => win.setTimeout(() => {{
                        syncDockOffset();
                        scrollToAnchor();
                    }}, ms));
                }};

                burstSync();

                if (win.__studymateDockCleanup) {{
                    win.__studymateDockCleanup();
                }}

                const sidebar = doc.querySelector('section[data-testid="stSidebar"]');
                const ro = (sidebar && typeof ResizeObserver !== 'undefined')
                    ? new ResizeObserver(burstSync)
                    : null;
                if (ro && sidebar) ro.observe(sidebar);

                const onTransitionEnd = () => burstSync();
                if (sidebar) sidebar.addEventListener('transitionend', onTransitionEnd, true);

                const onDocClick = () => burstSync();
                doc.addEventListener('click', onDocClick, true);
                win.addEventListener('resize', burstSync, {{ passive: true }});

                const pollId = win.setInterval(syncDockOffset, 500);

                win.__studymateDockCleanup = () => {{
                    if (ro) ro.disconnect();
                    if (sidebar) sidebar.removeEventListener('transitionend', onTransitionEnd, true);
                    doc.removeEventListener('click', onDocClick, true);
                    win.removeEventListener('resize', burstSync);
                    win.clearInterval(pollId);
                }};
            }})();
            </script>
            """,
            unsafe_allow_javascript=True,
        )

        valid_selection_ids = {GENERAL_DOC_ID, *doc_options.keys()}
        current_selection = st.session_state.get(
            'selected_vector_doc_id', ''
        )

        if current_selection not in valid_selection_ids:
            current_selection = ''
            st.session_state['selected_vector_doc_id'] = ''

        composer_locked = (
            active_operation is not None
            or is_streaming
            or is_indexing
        )

        submitted = False
        question_text = ''

        with st.container(key='studymate_composer'):

            selected_value = st.selectbox(
                'Study material',
                options=['', GENERAL_DOC_ID] + list(doc_options.keys()),
                format_func=lambda value: (
                    'Choose a study material...'
                    if not value
                    else (
                        'General question · No document retrieval'
                        if value == GENERAL_DOC_ID
                        else doc_options.get(value, value)
                    )
                ),
                key='selected_vector_doc_id',
                help='Choose General question for general topics, or one indexed document.',
                disabled=composer_locked,
            )

            input_locked = composer_locked or not selected_value
            is_general_selected = (selected_value == GENERAL_DOC_ID)

            with st.form(
                'chat_question_form',
                clear_on_submit=True
            ):
                input_col, action_col = st.columns(
                    [8.5, 1.5],
                    vertical_alignment='center'
                )

                with input_col:
                    question_text = st.text_input(
                        'Your question',
                        placeholder=(
                            'Generating answer...'
                            if is_streaming
                            else (
                                'Ask a general question...'
                                if is_general_selected
                                else 'Ask anything about your selected material...'
                            )
                        ),
                        label_visibility='collapsed',
                        disabled=input_locked,
                    )

                with action_col:
                    submitted = st.form_submit_button(
                        'Generating...' if is_streaming else 'Send',
                        type='primary',
                        use_container_width=True,
                        disabled=input_locked,
                    )

        if selected_value == GENERAL_DOC_ID:
            st.caption(
                'General mode: answers without document retrieval.'
            )
        elif doc_options:
            st.caption(
                'Retrieval is restricted to the selected document.'
            )

        # --------------------------------------------------
        # QUICK FOLLOW-UP BUTTONS (SCOPED TO ACTIVE DOC/MODE)
        # --------------------------------------------------

        incomplete_turn = st.session_state.get('last_incomplete_turn')
        incomplete_matches = bool(
            incomplete_turn
            and selected_value
            and incomplete_turn.get('doc_id') == selected_value
        )
        matching_saved = [
            item for item in chat_history
            if selected_value and item.get('doc_id') == selected_value
        ]
        if selected_value and not pending_chat and (matching_saved or incomplete_matches):
            with transcript:
                with st.container(horizontal=True):
                    if incomplete_matches:
                        if st.button(
                            'Continue',
                            key='followup_continue_btn',
                            icon=':material/play_arrow:',
                            type='primary',
                            width='content',
                            disabled=composer_locked,
                        ):
                            st.session_state['pending_chat'] = {
                                'question': 'Continue from exactly where your previous answer stopped without repeating content.',
                                'doc_id': None if selected_value == GENERAL_DOC_ID else selected_value,
                                'is_general': (selected_value == GENERAL_DOC_ID),
                                'qtime': time.strftime('%Y-%m-%d %H:%M:%S'),
                                'history_override': [{
                                    'question': incomplete_turn['question'],
                                    'answer': incomplete_turn['answer'],
                                }],
                            }
                            st.session_state['chat_streaming'] = True
                            st.session_state['chat_status'] = 'thinking'
                            st.session_state['scroll_to_bottom'] = True
                            st.rerun()
                    for label, prompt_text, icon_name in FOLLOWUP_PROMPTS:
                        if st.button(
                            label,
                            key=f"followup_{label.lower().replace(' ', '_').replace('-', '_')}",
                            icon=icon_name,
                            width='content',
                            disabled=composer_locked,
                        ):
                            override = (
                                [{
                                    'question': incomplete_turn['question'],
                                    'answer': incomplete_turn['answer'],
                                }]
                                if incomplete_matches
                                else None
                            )
                            st.session_state['pending_chat'] = {
                                'question': prompt_text,
                                'doc_id': None if selected_value == GENERAL_DOC_ID else selected_value,
                                'is_general': (selected_value == GENERAL_DOC_ID),
                                'qtime': time.strftime('%Y-%m-%d %H:%M:%S'),
                                'history_override': override,
                            }
                            st.session_state['chat_streaming'] = True
                            st.session_state['chat_status'] = 'thinking'
                            st.session_state['scroll_to_bottom'] = True
                            st.rerun()

        # --------------------------------------------------
        # STAGE & GENERATE ANSWER
        # --------------------------------------------------

        if submitted and not is_streaming:

            question = (question_text or '').strip()
            selected_doc_id = selected_value or None

            if not selected_doc_id:
                st.error('Select General question or one indexed study material.')

            elif not question:
                st.error('Enter a question before submitting.')

            else:
                st.session_state['last_incomplete_turn'] = None
                st.session_state['pending_chat'] = {
                    'question': question,
                    'doc_id': None if selected_doc_id == GENERAL_DOC_ID else selected_doc_id,
                    'is_general': (selected_doc_id == GENERAL_DOC_ID),
                    'qtime': time.strftime('%Y-%m-%d %H:%M:%S'),
                }
                st.session_state['chat_streaming'] = True
                st.session_state['chat_status'] = 'thinking'
                st.session_state['scroll_to_bottom'] = True
                st.rerun()

        if pending_chat:

            question = pending_chat['question']
            selected_doc_id = pending_chat.get('doc_id')
            is_general_chat = bool(pending_chat.get('is_general', False))
            qtime = pending_chat['qtime']
            history_scope_id = GENERAL_DOC_ID if is_general_chat else selected_doc_id
            scoped_history = get_recent_history(
                active_student['id'],
                history_scope_id,
                limit=MAX_HISTORY_TURNS,
            )
            if pending_chat.get('history_override'):
                scoped_history = scoped_history + list(pending_chat['history_override'])
            should_rerun_after = False

            try:

                with transcript:

                    with st.chat_message('user'):

                        st.markdown(question)
                        st.caption(f'Question · {qtime}')

                    with st.chat_message('assistant'):

                        output = st.empty()
                        output.markdown(
                            '<div class="studymate-thinking">'
                            '<span>'
                            + (
                                'Thinking about your general question'
                                if is_general_chat
                                else 'Thinking &amp; retrieving study context'
                            )
                            + '</span>'
                            '<span class="studymate-dots"><span></span><span></span><span></span></span>'
                            '</div>',
                            unsafe_allow_html=True,
                        )

                        st.html('<div id="studymate-transcript-end"></div>')

                        answer = ''
                        sources = []
                        complete = False
                        first_token = True

                        try:

                            for piece, meta in ask_stream(
                                active_student['id'],
                                question,
                                active_student['department'],
                                selected_doc_id,
                                history=scoped_history,
                            ):

                                if meta is not None:

                                    sources = meta.get(
                                        'sources', []
                                    )

                                    complete = meta.get(
                                        'complete', False
                                    )

                                else:

                                    if first_token and piece:
                                        first_token = False
                                        st.session_state['chat_status'] = 'generating'

                                    answer += piece

                                    output.markdown(
                                        answer + '▌'
                                    )

                            output.markdown(
                                answer or '_No response generated._'
                            )

                            atime = time.strftime(
                                '%Y-%m-%d %H:%M:%S'
                            )

                            if not complete:

                                if answer:
                                    st.session_state['last_incomplete_turn'] = {
                                        'doc_id': history_scope_id,
                                        'question': question,
                                        'answer': answer,
                                    }

                                st.warning(
                                    'The answer reached the generation '
                                    'limit and may be incomplete. '
                                    'Click Continue below or shorten '
                                    'the question. This response was '
                                    'not saved as a completed answer.'
                                )

                            else:

                                st.session_state['last_incomplete_turn'] = None
                                st.caption(
                                    f'Answer · {atime}'
                                )

                                if answer:
                                    save_chat(
                                        active_student['id'],
                                        question,
                                        answer,
                                        qtime,
                                        atime,
                                        doc_id=history_scope_id,
                                        sources=(None if is_general_chat else sources),
                                    )
                                    should_rerun_after = True

                            if sources and not is_general_chat:
                                _render_sources_expander(sources)

                        except RuntimeError as e:

                            output.empty()
                            st.warning(str(e))

                        except Exception as e:

                            output.empty()

                            st.error(
                                f'Could not generate answer: {e}. '
                                'Check Ollama and model installation.'
                            )

            finally:
                st.session_state['pending_chat'] = None
                st.session_state['chat_streaming'] = False
                st.session_state['chat_status'] = 'idle'
                st.session_state['scroll_to_bottom'] = False

            if should_rerun_after:
                st.rerun()

        else:
            st.html('<div id="studymate-transcript-end"></div>')
            st.session_state['scroll_to_bottom'] = False

    elif page=='My materials':
        st.subheader('Indexed study materials')
        docs=get_documents(active_student['id'])
        if not docs: st.info('No materials indexed yet.')
        for d in docs:
            with st.container(border=True):
                left,right=st.columns([4,1]); left.markdown(f"**{d['filename']}**"); left.caption(f"{d['chunks']} chunks · added {d['created_at']}")
                if right.button('Delete',key=f"delete_{d['id']}", disabled=(active_operation is not None or is_streaming or is_indexing)):
                    try:
                        with application_operation(operation='deleting', student_id=active_student['id']):
                            if d.get('vector_doc_id'): delete_document_vectors(active_student['id'],d['vector_doc_id'])
                            delete_document(active_student['id'],d['id']); st.success('Document and vectors deleted.'); st.rerun()
                    except Exception as e: st.error(f'Deletion failed: {e}')
        if docs:
            st.divider()
            if st.button('Clear all my study materials', disabled=(active_operation is not None or is_streaming or is_indexing)):
                st.session_state.confirm_clear=True
            if st.session_state.get('confirm_clear'):
                st.warning('This removes all indexed vectors and document records for your profile. Chat history and other students are preserved.')
                yes,no=st.columns(2)
                if yes.button('Confirm clear all',type='primary', disabled=(active_operation is not None or is_streaming or is_indexing)):
                    try:
                        with application_operation(operation='clearing', student_id=active_student['id']):
                            clear_student_vectors(active_student['id']); clear_documents(active_student['id'])
                        st.session_state.confirm_clear=False
                        st.success('Your study library has been cleared.'); st.rerun()
                    except Exception as e: st.error(f'Clear failed: {e}')
                if no.button('Cancel'): st.session_state.confirm_clear=False; st.rerun()

render_page_content()