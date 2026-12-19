from pathlib import Path
import sys
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from demo_rag.retriever import retrieve_context

st.set_page_config(page_title="RAG Demo (ChromaDB)", page_icon="🔎")
st.title("RAG Demo with ChromaDB")
st.caption("Local semantic search with expandable source citations")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander(f"Sources ({len(msg['sources'])})"):
                for i, src in enumerate(msg["sources"], start=1):
                    st.markdown(f"**{i}. `{src['source']}`**")
                    st.write(src["content"])
                    if i < len(msg["sources"]):
                        st.divider()

if prompt := st.chat_input("Ask a question about your indexed documents..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching local ChromaDB..."):
            result = retrieve_context({"user_input": prompt})
            sources = result.get("retrieved_docs", [])

        if sources:
            answer = (
                "Here are the most relevant passages found in your knowledge base "
                f"(top {len(sources)} matches):"
            )
            st.markdown(answer)
            with st.expander(f"Sources ({len(sources)})", expanded=True):
                for i, src in enumerate(sources, start=1):
                    st.markdown(f"**{i}. `{src['source']}`**")
                    st.write(src["content"])
                    if i < len(sources):
                        st.divider()
        else:
            answer = (
                "I couldn't find any matching passages. "
                "Make sure you ran `python scripts/ingest.py` first."
            )
            st.markdown(answer)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
