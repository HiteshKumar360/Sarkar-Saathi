import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "app"))
import streamlit as st
from rag import ask, Memory, data_version

st.set_page_config(page_title="Sarkari Saathi", page_icon="🇮🇳")
st.title("Sarkari Saathi")
st.caption("Ask about Indian government schemes in Hindi or English, then ask follow-up questions. "
           "Answers come only from official scheme text.")

if "memory" not in st.session_state:
    st.session_state.memory = Memory()
memory = st.session_state.memory

def show_sources(sources):
    if sources:
        st.markdown("**Sources**")
        for name, url in sources:
            st.markdown(f"- [{name}]({url})")

for turn in memory.turns:
    with st.chat_message("user"):
        st.write(turn["q"])
    with st.chat_message("assistant"):
        if turn["standalone"] != turn["q"]:
            st.caption(f"Understood as: {turn['standalone']}")
        st.write(turn["a"])
        show_sources(turn["sources"])

q = st.chat_input("Ask a question, e.g. Can a government employee get PM Kisan?")
if q:
    with st.chat_message("user"):
        st.write(q)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching schemes..."):
                text, sources, standalone = ask(q.strip(), memory)
            if standalone != q.strip():
                st.caption(f"Understood as: {standalone}")
            st.write(text)
            show_sources(sources)
        except Exception as e:
            st.error(f"Something went wrong: {e}")

with st.sidebar:
    st.write(f"Remembering the last {len(memory.turns)} question(s).")
    if st.button("Clear chat"):
        memory.clear()
        st.rerun()
st.caption(f"Data: {data_version()}")