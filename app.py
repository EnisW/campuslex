"""Streamlit interface. Run with: streamlit run app.py"""

from pathlib import Path

import streamlit as st

from campuslex import models
from campuslex.rag import Assistant, label
from campuslex.store import Store

DATABASE = Path(__file__).parent / "data" / "campuslex.db"

st.set_page_config(page_title="CampusLex", page_icon="📘")


@st.cache_resource(show_spinner="Modeller hazırlanıyor. İlk açılışta indirme birkaç dakika sürebilir.")
def load_assistant() -> Assistant:
    return Assistant(Store(DATABASE), models.FoundryBackend())


def show_message(message: dict) -> None:
    with st.chat_message(message["role"]):
        st.write(message["text"])
        if message.get("sources"):
            with st.expander("Kaynaklar"):
                for title, text in message["sources"]:
                    st.markdown(f"**{title}**")
                    st.text(text)


st.title("CampusLex")
st.caption("Yönetmeliğe sor, maddesiyle cevap al. Belgelerin bilgisayarından çıkmaz. Önemli kararlarda kaynak maddeyi kendin de oku.")

assistant = load_assistant()
messages = st.session_state.setdefault("messages", [])

with st.sidebar:
    st.header("Belgeler")
    with st.form("upload", clear_on_submit=True):
        files = st.file_uploader("PDF seç", type="pdf", accept_multiple_files=True)
        submitted = st.form_submit_button("Belgeleri ekle")
    if submitted:
        for file in files:
            try:
                with st.spinner(f"{file.name} işleniyor"):
                    added = assistant.add_pdf(file.name, file.getvalue())
                st.success(f"{file.name} eklendi." if added else f"{file.name} zaten ekli.")
            except Exception as error:  # one broken PDF should not block the others
                st.error(f"{file.name} eklenemedi: {error}")

    documents = assistant.store.documents()
    for document_id, name in documents:
        left, right = st.columns([2, 1])
        left.write(name)
        if right.button("Sil", key=f"delete-{document_id}", width="stretch"):
            assistant.store.delete(document_id)
            st.rerun()

if not documents:
    st.info("Başlamak için soldan bir yönetmelik PDF'i ekle.")

for message in messages:
    show_message(message)

question = st.chat_input("Örneğin: Staj en az kaç gün olmalı?", disabled=not documents)
if question:
    asked = {"role": "user", "text": question}
    show_message(asked)
    with st.spinner("Belgelerde aranıyor"):
        answer = assistant.ask(question)
    answered = {
        "role": "assistant",
        "text": answer.text,
        "sources": [(label(hit), hit.chunk.text) for hit in answer.sources],
    }
    show_message(answered)
    # Save both together so an interrupted question is not left unanswered.
    messages += [asked, answered]
