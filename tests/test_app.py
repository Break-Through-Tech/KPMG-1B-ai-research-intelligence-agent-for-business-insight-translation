"""Exercise the real Streamlit form offline, with only the research engine mocked."""
import copy
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import generation
import retrieval


RESULT = {
    "question": "Test research question?", "model": "test-model", "answered": True,
    "findings": [{"statement": "Research evidence.", "business_implication": "Possible use.",
                  "citations": ["2608.20316"]}],
    "sources": [{"id": "2608.20316", "title": "Routing research", "rank": 1,
                 "url": "https://arxiv.org/abs/2608.20316", "distance": 0.2}],
    "gaps": "", "note": "",
}

ACTIVE_PAPERS = [
    {"paper_id": f"https://arxiv.org/abs/{source_id}v1", "title": title}
    for source_id, title in [
        ("2610.13663", "A Multi-Agent LLM System for Automated Tuning of Specialized Neural Network Models"),
        ("2610.13693", "Calibration in One Go: Jointly Learning Accurate and Calibrated Neural Networks"),
        ("2610.13806", "FORTE: A Production Framework for Feature Evaluation and Deprecation in Industrial Recommender Systems"),
    ]
]


@pytest.fixture
def app(monkeypatch):
    st.cache_data.clear()
    st.cache_resource.clear()
    monkeypatch.setattr(retrieval, "load_chunks", lambda *_: copy.deepcopy(ACTIVE_PAPERS))
    monkeypatch.setattr(retrieval, "build_vector_store", lambda *_: (None, None))
    monkeypatch.setattr(retrieval, "search", lambda *_, **__: {"documents": [[]]})
    monkeypatch.setenv("GEMINI_API_KEY", "test-only-key")
    mock = Mock(return_value=copy.deepcopy(RESULT))
    monkeypatch.setattr(generation, "summarize", mock)
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception
    at.button(key="example_1").click().run()
    at.text_input(key="question").set_value(RESULT["question"])
    yield at, mock
    st.cache_data.clear()
    st.cache_resource.clear()


def submit(at):
    next(button for button in at.button if button.label == "Run research").click().run()
    assert not at.exception


def test_form_reuses_response_and_renders_citation_links(app):
    at, mock = app
    submit(at)
    submit(at)
    assert mock.call_count == 1
    markup = "\n".join(item.value for item in at.get("html"))
    assert 'href="https://arxiv.org/abs/2608.20316"' in markup
    assert 'target="_blank"' in markup
    at.button(key="nav_Home").click().run()
    assert "Open this question in the research workspace" not in "\n".join(
        item.value for item in at.get("html")
    )


@pytest.mark.parametrize("failure", [
    RuntimeError("temporary failure"),
    {**RESULT, "note": "The model's response couldn't be read."},
])
def test_failed_response_is_not_cached(app, failure):
    at, mock = app
    mock.side_effect = [failure, copy.deepcopy(RESULT)]
    submit(at)
    assert at.error
    submit(at)
    assert mock.call_count == 2
    assert at.session_state.result["answered"]


def test_rate_limit_explains_cooldown_and_preserves_previous_response(app):
    from google.genai import errors
    at, mock = app
    submit(at)
    at.text_input(key="question").set_value("Another question?")
    mock.side_effect = errors.APIError(429, {"error": {"message": "rate limited"}})
    submit(at)
    assert "quota" in at.warning[0].value
    assert at.session_state.result == RESULT
    submit(at)
    assert mock.call_count == 2
    assert "Wait" in at.warning[0].value


def test_cooldown_allows_cached_answers_and_another_model(app, monkeypatch):
    from google.genai import errors
    at, mock = app
    submit(at)
    at.text_input(key="question").set_value("Another question?")
    mock.side_effect = errors.APIError(429, {"error": {
        "message": "quota exceeded", "details": [{
            "@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "43895s",
        }],
    }})
    submit(at)
    assert "12 hours" in at.warning[0].value
    submit(at)
    assert "12 hours" in at.warning[0].value
    assert "quota exceeded" in at.code[0].value
    assert mock.call_count == 2
    at.text_input(key="question").set_value(RESULT["question"])
    submit(at)
    assert mock.call_count == 2
    assert not at.warning
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash-lite-test")
    mock.side_effect = None
    submit(at)
    assert mock.call_count == 3


def test_model_change_does_not_reuse_previous_models_answer(app, monkeypatch):
    at, mock = app
    submit(at)
    monkeypatch.setenv("GEMINI_MODEL", "another-model")
    submit(at)
    assert mock.call_count == 2


def test_saved_insights_keep_clickable_citations(app):
    at, _ = app
    submit(at)
    at.button(key="save_result").click().run()
    at.button(key="nav_Saved Insights").click().run()
    assert not at.exception
    assert 'href="https://arxiv.org/abs/2608.20316"' in "\n".join(
        item.value for item in at.get("html")
    )


def test_saving_a_new_answer_replaces_old_answer_without_duplicates(app):
    at, mock = app
    submit(at)
    at.button(key="save_result").click().run()
    assert len(at.session_state.saved_insights) == 1
    updated = copy.deepcopy(RESULT)
    updated["model"] = "another-model"
    updated["findings"][0]["statement"] = "Updated evidence."
    st.cache_data.clear()
    mock.return_value = updated
    submit(at)
    assert at.button(key="save_result").label == "Update saved insight"
    at.button(key="save_result").click().run()
    assert [item.value for item in at.success] == ["Saved insight updated."]
    assert len(at.session_state.saved_insights) == 1
    assert at.session_state.saved_insights[0]["result"] == updated
    at.button(key="save_result").click().run()
    assert [item.value for item in at.info] == ["Already saved."]
    at.button(key="nav_Saved Insights").click().run()
    assert "Updated evidence." in [item.value for item in at.markdown]


def test_home_suggestions_use_the_current_collection(app):
    at, mock = app
    at.button(key="nav_Home").click().run()
    markup = "\n".join(item.value for item in at.get("html"))
    assert "multi-agent AI systems automate the tuning" in markup
    assert "calibration during training" in markup
    assert "remove unnecessary features from recommender systems" in markup
    assert "cheaper and more capable AI models" not in markup
    assert "recorded computer activity" not in markup
    at.button(key="example_1").click().run()
    assert not at.exception
    assert "tuning of specialized neural network models" in at.text_input(key="question").value
    assert mock.call_count == 0


def test_suggestions_follow_replaced_collection_without_duplicate_papers(app, monkeypatch):
    at, _ = app
    paper = {"paper_id": "https://arxiv.org/abs/2612.00001v1", "title": "A Fresh Research Paper"}
    monkeypatch.setattr(retrieval, "load_chunks", lambda *_: [paper, paper])
    at.button(key="nav_Home").click().run()
    assert not at.exception
    examples = [button for button in at.button if button.label == "Open in Research"]
    assert len(examples) == 1
    markup = "\n".join(item.value for item in at.get("html"))
    assert "A Fresh Research Paper" in markup
    assert "Model tuning" not in markup
    at.button(key="example_1").click().run()
    assert "A Fresh Research Paper" in at.text_input(key="question").value


@pytest.mark.parametrize("missing_file", [False, True])
def test_no_suggestions_when_collection_is_empty_or_missing(app, monkeypatch, missing_file):
    at, mock = app
    loader = Mock(side_effect=FileNotFoundError) if missing_file else Mock(return_value=[])
    monkeypatch.setattr(retrieval, "load_chunks", loader)
    at.button(key="nav_Home").click().run()
    assert not at.exception
    assert not [button for button in at.button if button.label == "Open in Research"]
    assert any("once the arXiv research collection is available" in item.value for item in at.info)
    assert mock.call_count == 0


def test_search_index_refreshes_when_active_papers_change(app, monkeypatch):
    at, _ = app
    builder = Mock(return_value=(None, None))
    monkeypatch.setattr(retrieval, "build_vector_store", builder)
    submit(at)
    assert builder.call_count == 1
    updated_papers = ACTIVE_PAPERS + [{
        "paper_id": "https://arxiv.org/abs/2612.00001v1", "title": "A Fresh Research Paper",
    }]
    monkeypatch.setattr(retrieval, "load_chunks", lambda *_: updated_papers)
    submit(at)
    assert builder.call_count == 2
    assert builder.call_args.args[0] == updated_papers
