import pandas as pd
import pytest

from src.retrieval import GitaRetriever


class FakeModel:
    def encode(self, texts, **kwargs):
        import numpy as np
        # Deterministic two-dimensional vectors for unit tests.
        if isinstance(texts, str):
            texts = [texts]
        return np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (len(texts), 1))


@pytest.fixture
def retriever(tmp_path, monkeypatch):
    import src.retrieval as module

    class FakeIndex:
        def __init__(self, dimension):
            self.vectors = None
        def add(self, vectors):
            self.vectors = vectors
        def search(self, query, k):
            import numpy as np
            scores = np.ones((1, k), dtype=np.float32)
            indices = np.arange(k, dtype=np.int64).reshape(1, -1)
            return scores, indices

    monkeypatch.setattr(module, "SentenceTransformer", lambda name: FakeModel())
    monkeypatch.setattr(module.faiss, "IndexFlatIP", FakeIndex)
    path = tmp_path / "verses.csv"
    pd.DataFrame([
        {"Chapter": 2, "Verse": 47, "Shloka": "कर्मण्येवाधिकारस्ते", "Transliteration": "karmaṇy-evādhikāras te", "HinMeaning": "कर्म पर अधिकार है।", "EngMeaning": "You have a right to perform your duty."},
        {"Chapter": 2, "Verse": 48, "Shloka": "योगस्थः कुरु कर्माणि", "Transliteration": "yogasthaḥ kuru karmāṇi", "HinMeaning": "योग में स्थित होकर कर्म करो।", "EngMeaning": "Perform your actions with equanimity."},
    ]).to_csv(path, index=False)
    return GitaRetriever(path)


def test_exact_lookup_returns_expected_verse(retriever):
    result = retriever.exact_lookup(2, 47)
    assert result is not None
    assert result.reference == "Bhagavad Gita 2.47"
    assert "duty" in result.english


def test_parse_reference():
    assert GitaRetriever.parse_reference("Chapter 2 shloka 47") == (2, 47)
    assert GitaRetriever.parse_reference("2.47") == (2, 47)
    assert GitaRetriever.parse_reference("How do I stay calm?") is None


def test_semantic_search_returns_results(retriever):
    results = retriever.search("How should I perform my duty?", top_k=2)
    assert len(results) == 2
    assert results[0].score is not None


def test_invalid_top_k(retriever):
    with pytest.raises(ValueError):
        retriever.search("duty", top_k=0)
