import unittest

from modules.embeddings import HashEmbeddingProvider, cosine_similarity


class EmbeddingTests(unittest.TestCase):
    def test_hash_embeddings_are_normalized_and_identical_text_is_identical(self):
        provider = HashEmbeddingProvider()
        a, b, c = provider.embed([
            "The business grew because we focused on one customer.",
            "The business grew because we focused on one customer.",
            "A completely different topic about a football match.",
        ])
        self.assertAlmostEqual(cosine_similarity(a, b), 1.0, places=6)
        self.assertLess(cosine_similarity(a, c), 0.35)
        self.assertAlmostEqual(sum(x * x for x in a), 1.0, places=5)

    def test_english_words_are_tokenized_into_meaningful_features(self):
        provider = HashEmbeddingProvider()
        a, b, c = provider.embed([
            "The QUICK brown fox jumps over the lazy dog",
            "the quick brown fox jumps over the lazy dog",
            "SQL databases and inventory management",
        ])
        self.assertGreater(cosine_similarity(a, b), 0.99)
        self.assertLess(cosine_similarity(a, c), 0.35)
        self.assertGreater(sum(v != 0 for v in a), 8)
        self.assertGreater(sum(v != 0 for v in c), 8)

    def test_arabic_and_unicode_text_is_normalized_and_nonempty(self):
        provider = HashEmbeddingProvider()
        a, b, unrelated = provider.embed([
            "مَرْحَبًا بالعَالَم — café 東京",
            "مرحبا بالعالم — CAFÉ 東京",
            "كرة القدم والهدف الجميل",
        ])
        self.assertGreater(cosine_similarity(a, b), 0.85)
        self.assertLess(cosine_similarity(a, unrelated), 0.4)
        self.assertGreater(sum(v != 0 for v in a), 5)
        self.assertTrue(all(v == v for v in a))  # no NaN values

    def test_empty_or_punctuation_only_input_is_safe(self):
        provider = HashEmbeddingProvider()
        empty, punctuation, text = provider.embed(["", "... !!! ـــ", "meaningful text"])
        self.assertEqual(sum(abs(v) for v in empty), 0.0)
        self.assertEqual(sum(abs(v) for v in punctuation), 0.0)
        self.assertEqual(cosine_similarity(empty, punctuation), 0.0)
        self.assertEqual(cosine_similarity(empty, text), 0.0)
        self.assertEqual(cosine_similarity(empty, [1.0]), 0.0)


if __name__ == "__main__":
    unittest.main()


def test_optional_sentence_transformer_is_lazy_and_download_off_by_default():
    from modules.embeddings import SentenceTransformerProvider

    provider = SentenceTransformerProvider()
    assert provider._model is None
    assert provider.allow_download is False
    assert provider.device == "cpu"
    assert "multilingual" in provider.model_name or "paraphrase" in provider.model_name


def test_arabic_diacritics_and_tatweel_are_normalized_by_fallback():
    provider = HashEmbeddingProvider()
    assert provider._tokens("مَرْحَبًا بِكـ") == provider._tokens("مرحبا بك")


def test_candidate_pool_embedding_is_batched_once(monkeypatch):
    import modules.candidate_engine as engine

    real_provider = HashEmbeddingProvider
    calls = []

    class CountingProvider:
        def __init__(self, dimensions=192):
            self.inner = real_provider(dimensions=dimensions)

        def embed(self, texts):
            calls.append(list(texts))
            return self.inner.embed(texts)

    monkeypatch.setattr(engine, "HashEmbeddingProvider", CountingProvider)
    monkeypatch.delenv("CLIP_STUDIO_EMBEDDING_PROVIDER", raising=False)
    candidates = [
        engine.Candidate(1, 0, 8, "مرحبا بالعالم", 0.2, 0.4),
        engine.Candidate(2, 1, 9, "Hello mixed عربي", 0.3, 0.5),
    ]
    vectors = engine._embedding_vectors_for_candidates(candidates)
    assert len(vectors) == 2
    assert len(calls) == 1
    assert calls[0] == [candidate.text for candidate in candidates]


def test_optional_sentence_transformer_resolves_only_local_cache_without_download(monkeypatch):
    import sys
    import types
    from modules.embeddings import SentenceTransformerProvider

    calls = {}

    class FakeSentenceTransformer:
        def __init__(self, model_name, **kwargs):
            calls["model_name"] = model_name
            calls["model_kwargs"] = kwargs

    def fake_snapshot_download(model_name, *, local_files_only=False):
        calls["snapshot"] = (model_name, local_files_only)
        return "/local/hf/cache/snapshot"

    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=FakeSentenceTransformer))
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=fake_snapshot_download))
    provider = SentenceTransformerProvider("organization/multilingual-model", allow_download=False)
    model = provider._load_model()

    assert model is provider._model
    assert calls["snapshot"] == ("organization/multilingual-model", True)
    assert calls["model_name"] == "/local/hf/cache/snapshot"
    assert calls["model_kwargs"] == {"device": "cpu"}


def test_optional_sentence_transformer_download_requires_explicit_opt_in(monkeypatch):
    import sys
    import types
    from modules.embeddings import SentenceTransformerProvider

    calls = {}

    class FakeSentenceTransformer:
        def __init__(self, model_name, **kwargs):
            calls["model_name"] = model_name
            calls["kwargs"] = kwargs

    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=FakeSentenceTransformer))
    provider = SentenceTransformerProvider("organization/multilingual-model", allow_download=True)
    provider._load_model()
    assert calls["model_name"] == "organization/multilingual-model"
    assert calls["kwargs"] == {"device": "cpu"}
