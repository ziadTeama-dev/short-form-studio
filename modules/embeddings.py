"""Embedding abstraction used for candidate similarity and future learning."""
from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from pathlib import Path
from typing import Protocol, Sequence


class EmbeddingProvider(Protocol):
    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        ...


class HashEmbeddingProvider:
    """Dependency-free lexical/character fingerprint fallback.

    Token and character shingles are hashed into a fixed vector. This provides
    deterministic lexical similarity, not semantic understanding or a true
    sentence embedding model.
    """

    def __init__(self, dimensions: int = 384) -> None:
        if dimensions < 32:
            raise ValueError("dimensions must be >= 32")
        self.dimensions = dimensions

    @staticmethod
    def _tokens(text: str) -> list[str]:
        """Normalize text without discarding Unicode words (including Arabic).

        ``re``'s ``\\w`` is Unicode-aware unless ASCII mode is requested. Keep
        that property intentionally: the previous pattern escaped the slash
        and ``w`` inside a character class, effectively treating only literal
        ``w``/apostrophe/backslash as word characters.
        """
        normalized = unicodedata.normalize("NFKC", str(text)).casefold()
        # Arabic tatweel and combining marks are presentation/diacritic noise
        # for this lightweight lexical fallback. Other scripts' marks are
        # retained; only Arabic harakat are removed.
        normalized = normalized.replace("ـ", "")
        normalized = re.sub(r"[\u064b-\u065f\u0670\u06d6-\u06ed]", "", normalized)
        return re.findall(r"[\w]+(?:['’][\w]+)*", normalized, flags=re.UNICODE)

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        result: list[list[float]] = []
        for text in texts:
            vector = [0.0] * self.dimensions
            tokens = self._tokens(text)
            # Word unigrams and adjacent bigrams provide useful lexical
            # similarity. Character n-grams also preserve signal for short
            # strings, compounds, mixed-script phrases, and inflected words.
            features = [f"w:{token}" for token in tokens]
            features.extend(f"b:{tokens[i]} {tokens[i + 1]}" for i in range(len(tokens) - 1))
            for token in tokens:
                wrapped = f"^{token}$"
                if len(token) >= 3:
                    features.extend(f"c:{wrapped[i:i + 3]}" for i in range(len(wrapped) - 2))
            for feature in features:
                digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
                idx = int.from_bytes(digest, "big") % self.dimensions
                vector[idx] += 1.0
            norm = math.sqrt(sum(v * v for v in vector))
            # Zero vectors are intentional for empty/punctuation-only input;
            # cosine_similarity handles them safely and deterministically.
            result.append([v / norm for v in vector] if norm else vector)
        return result


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        return 0.0
    norm_a = math.sqrt(sum(float(x) * float(x) for x in a))
    norm_b = math.sqrt(sum(float(y) * float(y) for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    value = sum(float(x) * float(y) for x, y in zip(a, b)) / (norm_a * norm_b)
    return max(-1.0, min(1.0, value))



class SentenceTransformerProvider:
    """Optional multilingual embedding provider with lazy, CPU-safe loading.

    No model is loaded at construction time. By default the transformer is
    restricted to locally cached files, so selecting this provider never
    silently downloads model weights. Set ``allow_download=True`` only when an
    explicit model download is acceptable. A multilingual checkpoint is
    recommended for Arabic/English mixed-content similarity.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        *,
        allow_download: bool = False,
        device: str = "cpu",
    ) -> None:
        if not str(model_name or "").strip():
            raise ValueError("model_name must be a non-empty model identifier or local path")
        self.model_name = str(model_name).strip()
        self.allow_download = bool(allow_download)
        self.device = str(device or "cpu")
        self._model = None

    def _load_model(self):
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except Exception as exc:  # optional dependency, imported only on opt-in use
            raise RuntimeError(
                "sentence-transformers is not installed. Keep the default hash provider, "
                "or install the optional dependency and pre-cache a multilingual model."
            ) from exc

        model_reference = self.model_name
        if not self.allow_download and not Path(model_reference).exists():
            # Resolve the repository ID strictly from the local HF cache first.
            # Passing the resolved snapshot path to SentenceTransformer avoids
            # its own config/module discovery attempting any network download.
            try:
                from huggingface_hub import snapshot_download  # type: ignore
                model_reference = str(snapshot_download(self.model_name, local_files_only=True))
            except Exception as exc:
                raise RuntimeError(
                    f"Multilingual model '{self.model_name}' is not available in the local model cache. "
                    "Pre-cache it or explicitly set CLIP_STUDIO_ALLOW_EMBEDDING_DOWNLOAD=true."
                ) from exc
        self._model = SentenceTransformer(model_reference, device=self.device)
        return self._model

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load_model()
        vectors = model.encode(list(texts), normalize_embeddings=True, convert_to_numpy=True)
        return [list(map(float, row)) for row in vectors]
