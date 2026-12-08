"""Regressions for bibliography pollution and generation context."""
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from generation import build_prompt, collect_sources, expand_neighbor_context
from preprocessing import preprocess_papers, study_body


def test_bibliography_is_removed_before_chunking():
    for heading in ("References", "BIBLIOGRAPHY", "7 References", "7. References"):
        text = f"Abstract\nRouting models balances quality and cost.\n{heading}\nAUTHOR_LIST"
        paper = {"title": "Study", "text": text, "entry_id": "study",
                 "authors": [], "published": "", "categories": [], "pdf_url": ""}
        chunks = preprocess_papers([paper])
        assert chunks and "balances quality and cost" in chunks[0]["text"]
        assert all("AUTHOR_LIST" not in chunk["text"] for chunk in chunks)


def test_prose_mentions_and_abstract_only_records_are_preserved():
    text = "The method references earlier findings.\nThe conclusion follows."
    assert study_body(text) == text
    assert study_body("References to earlier work are discussed here.") != ""
    paper = {"title": "Study", "abstract": "References\nAn abstract, not a PDF section.",
             "entry_id": "study", "authors": [], "published": "", "categories": [], "pdf_url": ""}
    assert "An abstract" in preprocess_papers([paper])[0]["text"]


def test_opening_context_is_included_only_for_selected_papers():
    chunks = [{"paper_id": "selected", "chunk_id": i, "text": f"passage {i}"} for i in range(8)]
    chunks.append({"paper_id": "other", "chunk_id": 0, "text": "UNSELECTED"})
    results = {"documents": [["passage 6"]], "metadatas": [[chunks[6]]], "distances": [[0.1]]}
    expanded = expand_neighbor_context(results, chunks)
    assert expanded["documents"][0] == ["passage 0", "passage 1", "passage 5", "passage 6", "passage 7"]
    assert "UNSELECTED" not in build_prompt("question", collect_sources(expanded))
    near_start = {"documents": [["passage 1"]], "metadatas": [[chunks[1]]]}
    assert expand_neighbor_context(near_start, chunks)["documents"][0] == ["passage 0", "passage 1", "passage 2"]


@pytest.mark.skipif(os.getenv("RUN_STUDY_REGRESSION") != "1", reason="Set RUN_STUDY_REGRESSION=1 for real PDF/embedding regression")
def test_readme_question_receives_research_evidence(tmp_path, monkeypatch):
    """Actual PDFs, embeddings and Chroma; no Gemini or canned model answer."""
    import retrieval
    from ingestion import load_local_papers
    from evaluation import evaluate_retrieval

    data = Path(__file__).resolve().parent.parent / "data"
    chunks = preprocess_papers(load_local_papers(data))
    monkeypatch.setattr(retrieval, "CHROMA_PATH", str(tmp_path / "chroma"))
    collection, model = retrieval.build_vector_store(chunks)
    question = "How can a company choose between cheaper and more capable AI models while controlling cost?"
    results = retrieval.search(question, collection, model)
    assert "Pandora" in results["metadatas"][0][0]["title"]
    expanded = expand_neighbor_context(results, chunks)
    sources = collect_sources(expanded)
    routing = next(source for source in sources if source["id"] == "2608.20316")
    evidence = " ".join(routing["texts"])
    assert "lowest cost" in evidence
    assert "value estimation has a cost" in evidence
    assert "closed-form value-of-information" in evidence
    assert evidence in build_prompt(question, sources)
    metrics = evaluate_retrieval(collection, model)
    assert metrics["recall_at_k"] == 1.0
