# Chat page. Run with: streamlit run ui/streamlit_app.py
import json
import os

import requests
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="RAG Knowledge Assistant")
st.title("RAG Knowledge Assistant")
st.caption(
    "Ask about the documents in the knowledge base (21 research papers on retrieval and "
    "language models, plus anything you upload). Answers cite the page and say "
    "\"I don't know\" when the documents do not contain the answer."
)

if "messages" not in st.session_state:
    st.session_state.messages = []


def api_error(e):
    return f"Could not reach the service ({type(e).__name__}: {e})"


# ---- Sidebar: upload and the list of uploaded files ----
with st.sidebar:
    st.header("Add your own documents")
    uploaded = st.file_uploader("PDF or Markdown file", type=["pdf", "md"])
    if uploaded is not None and st.button("Add to the knowledge base"):
        with st.spinner("Reading and indexing the file..."):
            try:
                r = requests.post(
                    f"{API}/upload",
                    files={"file": (uploaded.name, uploaded.getvalue())},
                    timeout=600,
                )
                if r.ok:
                    info = r.json()
                    st.success(f"Added \"{info['title']}\" ({info['chunks']} passages).")
                else:
                    st.error(r.json().get("detail", "The upload failed."))
            except requests.RequestException as e:
                st.error(api_error(e))

    try:
        docs = requests.get(f"{API}/documents", timeout=10).json()
        mine = [d for d in docs if d["uploaded"]]
        st.caption(f"{len(docs) - len(mine)} papers + {len(mine)} uploaded files")
        for d in mine:
            left, right = st.columns([4, 1])
            left.write(d["title"])
            if right.button("✕", key=f"del_{d['doc_id']}", help="Remove this file"):
                requests.delete(f"{API}/documents/{d['doc_id']}", timeout=30)
                st.rerun()
    except requests.RequestException:
        st.caption("The service is not reachable.")


def show_citations(citations):
    for c in citations:
        unit = c.get("unit", "page")
        with st.expander(f"[{c['n']}] {c['title']}, {unit} {c['page']}"):
            st.write(c["text"])


def send_feedback(index, helpful):
    m = st.session_state.messages[index]
    question = st.session_state.messages[index - 1]["content"]
    try:
        requests.post(
            f"{API}/feedback",
            json={
                "question": question,
                "answer": m["content"],
                "helpful": helpful,
                "chunk_ids": [c["chunk_id"] for c in m.get("citations", [])],
            },
            timeout=10,
        ).raise_for_status()
        m["feedback"] = "up" if helpful else "down"
    except requests.RequestException:
        m["feedback"] = "failed"


def show_feedback(index, message):
    if message.get("error"):
        return
    state = message.get("feedback")
    if state in ("up", "down"):
        st.caption("Thanks for the feedback.")
    else:
        a, b, _ = st.columns([1, 1, 8])
        a.button("👍", key=f"up_{index}", on_click=send_feedback, args=(index, True))
        b.button("👎", key=f"down_{index}", on_click=send_feedback, args=(index, False))
        if state == "failed":
            st.caption("Could not save the feedback. Try again.")


for i, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        st.write(message["content"])
        if message["role"] == "assistant":
            show_citations(message.get("citations", []))
            show_feedback(i, message)

question = st.chat_input("Ask a question about the documents")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        box = st.empty()
        box.write("Searching the documents...")
        text, final, error = "", None, None
        try:
            with requests.post(
                f"{API}/ask/stream", json={"question": question}, stream=True, timeout=120
            ) as r:
                r.raise_for_status()
                r.encoding = "utf-8"
                for line in r.iter_lines(decode_unicode=True):
                    if not line or not line.startswith("data: "):
                        continue
                    event = json.loads(line[6:])
                    if event["type"] == "token":
                        text += event["data"]
                        box.write(text)
                    elif event["type"] == "done":
                        final = event["data"]
                    elif event["type"] == "error":
                        error = event["data"]
        except requests.RequestException as e:
            error = api_error(e)

        if error:
            box.error(error)
            st.session_state.messages.append(
                {"role": "assistant", "content": error, "error": True}
            )
        else:
            # The final answer replaces the streamed text (an unsupported answer becomes "I don't know")
            box.write(final["answer"])
            show_citations(final["citations"])
            st.session_state.messages.append(
                {"role": "assistant", "content": final["answer"], "citations": final["citations"]}
            )
    # Redraw so the feedback buttons appear under the new answer
    st.rerun()
