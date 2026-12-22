from pathlib import Path

import streamlit as st
from streamlit.testing.v1 import AppTest

from campuslex import models, store
from campuslex.rag import Assistant
from tests.fakes import FakeBackend

ROOT = Path(__file__).parent.parent


def test_question_and_answer_flow(tmp_path, monkeypatch):
    database = store.Store(tmp_path / "test.db")
    monkeypatch.setattr(models, "FoundryBackend", FakeBackend)
    monkeypatch.setattr(store, "Store", lambda path: database)
    st.cache_resource.clear()

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not app.exception
    assert app.chat_input[0].disabled

    pdf = ROOT / "examples" / "ornek_yonerge.pdf"
    Assistant(database, FakeBackend()).add_pdf(pdf.name, pdf.read_bytes())
    app.run()
    app.chat_input[0].set_value("Staj süresi en az kaç iş günü?").run()
    assert not app.exception
    assert [message.name for message in app.chat_message] == ["user", "assistant"]
