# Chat page. Run with: streamlit run ui/streamlit_app.py
import json
import os

import requests
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="RAG Knowledge Assistant")
st.title("RAG Knowledge Assistant")
st.caption(
    "Ask about 21 research papers on retrieval and language models. Answers cite the paper "
    "and page, and say \"I don't know\" when the papers do not contain the answer."
)

if "messages" not in st.session_state:
    st.session_state.messages = []


def show_citations(citations):
    for c in citations:
        with st.expander(f"[{c['n']}] {c['title']}, page {c['page']}"):
            st.write(c["text"])


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])
        show_citations(message.get("citations", []))

question = st.chat_input("Ask a question about the papers")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        box = st.empty()
        box.write("Searching the papers...")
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
            error = f"Could not get an answer from the service ({type(e).__name__}: {e})"

        if error:
            box.error(error)
            st.session_state.messages.append({"role": "assistant", "content": error})
        else:
            # The final answer replaces the streamed text (an unsupported answer becomes "I don't know")
            box.write(final["answer"])
            show_citations(final["citations"])
            st.session_state.messages.append(
                {"role": "assistant", "content": final["answer"], "citations": final["citations"]}
            )