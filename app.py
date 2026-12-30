"""The web page. Run locally with: streamlit run app.py"""
import hashlib
import re

import streamlit as st
from fastembed import TextEmbedding

import rag

MAX_FILES = 5
MAX_QUESTIONS = 25  # per visitor session, protects your shared free quota

st.set_page_config(page_title="Ask your PDF", page_icon="📄")


@st.cache_resource(show_spinner="Starting up (first visit takes a little longer)...")
def get_embedder():
    return TextEmbedding(rag.EMBED_MODEL, threads=2)


def secret(name):
    try:
        return st.secrets.get(name, "")
    except FileNotFoundError:
        return ""


def build_index(files):
    chunks, warnings = [], []
    for name, data in files:
        bar = st.progress(0.0, text=f"Reading {name}")
        try:
            pages, notes = rag.read_pdf(data, name, lambda p: bar.progress(p, text=f"Reading {name}"))
            warnings += notes
            new = rag.chunk_pages(pages, name)
            if not new:
                warnings.append(f"{name}: no readable text was found.")
            chunks += new
        except Exception as e:
            reason = "it is password protected" if "password" in str(e).lower() else "the file may be damaged"
            warnings.append(f"{name} could not be opened: {reason}.")
        bar.empty()
    if not chunks:
        return None, warnings
    with st.spinner(f"Indexing {len(chunks)} passages..."):
        return rag.Index(chunks, get_embedder()), warnings


def show_answer(answer):
    st.markdown(answer.replace("$", r"\$"))  # otherwise $5 ... $10 is drawn as maths


def show_sources(answer, sources):
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    cited = [n for n in sorted(cited) if 1 <= n <= len(sources)]
    if not cited:
        return
    with st.expander(f"Sources ({len(cited)})"):
        for n in cited:
            s = sources[n - 1]
            st.markdown(f"**[{n}]** page {s.page}")
            st.caption(s.file)
            st.text(s.text)


state = st.session_state
state.setdefault("doc_id", None)
state.setdefault("index", None)
state.setdefault("warnings", [])
state.setdefault("chat", [])  # list of (question, answer, sources)
state.setdefault("asked", 0)

st.title("Ask your PDF")
st.write("Upload PDFs, ask a question, and get an answer with page references.")

with st.sidebar:
    uploads = st.file_uploader("PDF files", type="pdf", accept_multiple_files=True)
    st.caption("Files stay in memory for this session only. The passages relevant to your question "
               "are sent to Google Gemini or Groq, whose free plans may use them to improve "
               "their products. Do not upload confidential documents.")
    with st.expander("Use your own free Gemini key"):
        own_key = st.text_input("Gemini API key", type="password",
                                help="Get one at aistudio.google.com. It is not stored.")
    if st.button("Clear chat"):
        state.chat = []

if not uploads:
    state.doc_id, state.index, state.warnings, state.chat = None, None, [], []
    st.info("Upload one or more PDFs in the sidebar to begin.")
    st.stop()

if len(uploads) > MAX_FILES:
    st.error(f"Please upload at most {MAX_FILES} files.")
    st.stop()

files = [(f.name, f.getvalue()) for f in uploads]
doc_id = hashlib.sha256(b"".join(hashlib.sha256(d).digest() for _, d in files)).hexdigest()
if doc_id != state.doc_id:  # only re-index when the files change
    state.chat = []
    state.index, state.warnings = build_index(files)
    state.doc_id = doc_id

for w in state.warnings:
    st.warning(w)
if state.index is None:
    st.stop()

for q, a, src in state.chat:
    st.chat_message("user").write(q)
    with st.chat_message("assistant"):
        show_answer(a)
        show_sources(a, src)

question = st.chat_input("Ask something about your PDFs", max_chars=1000)
if question:
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        if state.asked >= MAX_QUESTIONS and not own_key:
            st.warning("You have reached the question limit for this session. "
                       "Add your own free Gemini key in the sidebar to continue.")
            st.stop()
        history = [(q, a) for q, a, _ in state.chat]
        keys = {"gemini": own_key} if own_key else {
            "gemini": secret("GEMINI_API_KEY"), "groq": secret("GROQ_API_KEY")}
        try:
            with st.spinner("Searching your PDFs..."):
                sources = rag.retrieve(state.index, question, history)
                answer = rag.ask_llm(rag.build_messages(question, sources, history), keys)
        except rag.LLMError as e:
            st.error(f"No answer this time ({e}). Try again in a minute, "
                     "or add your own free Gemini key in the sidebar.")
            st.stop()
        state.asked += 1
        show_answer(answer)
        show_sources(answer, sources)
        state.chat.append((question, answer, sources))
