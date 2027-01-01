from __future__ import annotations

import math
import re
from collections import Counter
from typing import AbstractSet, Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from chronis.models import (
    MemoryRecord,
    RetrievalHit,
    parse_utc_datetime,
)
from chronis.privacy import analyze_text_safety, is_eligible_for_retrieval
from chronis.ranking import fuse_rankings
from chronis.storage import MemoryStore

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*", re.I)

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "did", "do",
    "does", "for", "from", "has", "have", "i", "in", "is", "it", "me",
    "my", "of", "on", "or", "so", "that", "the", "this", "to", "was",
    "were", "what", "when", "where", "which", "who", "why", "with", "would",
}


def tokenize(text: str, remove_stopwords: bool = True) -> List[str]:

    raw_tokens = [tok.lower() for tok in _TOKEN_RE.findall(text)]
    tokens: List[str] = []
    for tok in raw_tokens:
        if remove_stopwords and tok in _STOPWORDS:
            continue
        tokens.append(tok)

        if "-" in tok:
            for part in tok.split("-"):
                if part and (not remove_stopwords or part not in _STOPWORDS):
                    tokens.append(part)
    return tokens


class BM25Index:

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._doc_tokens: Dict[str, List[str]] = {}
        self._doc_tf: Dict[str, Counter] = {}
        self._doc_len: Dict[str, int] = {}
        self._df: Counter = Counter()
        self._avgdl: float = 0.0

    def rebuild(self, records: Sequence[MemoryRecord], tombstones: AbstractSet[str] = frozenset()) -> None:

        self._doc_tokens.clear()
        self._doc_tf.clear()
        self._doc_len.clear()
        self._df.clear()

        for rec in records:
            if not is_eligible_for_retrieval(rec) or rec.id in tombstones:
                continue
            tokens = tokenize(self._doc_text(rec))
            self._doc_tokens[rec.id] = tokens
            tf = Counter(tokens)
            self._doc_tf[rec.id] = tf
            self._doc_len[rec.id] = len(tokens)
            for term in tf.keys():
                self._df[term] += 1

        self._recompute_avgdl()

    def remove(self, doc_id: str) -> bool:

        if doc_id not in self._doc_tf:
            return False
        tf = self._doc_tf.pop(doc_id)
        self._doc_tokens.pop(doc_id, None)
        self._doc_len.pop(doc_id, None)
        for term in tf.keys():
            self._df[term] -= 1
            if self._df[term] <= 0:
                del self._df[term]
        self._recompute_avgdl()
        return True

    def contains(self, doc_id: str) -> bool:
        return doc_id in self._doc_tf

    @property
    def doc_ids(self) -> Set[str]:
        return set(self._doc_tf.keys())

    def _recompute_avgdl(self) -> None:
        n = len(self._doc_len)
        self._avgdl = (sum(self._doc_len.values()) / float(n)) if n > 0 else 0.0

    @staticmethod
    def _doc_text(rec: MemoryRecord) -> str:

        return f"speaker {rec.speaker} subject {rec.subject} {rec.timestamp[:7]} {rec.text}"

    def search(
        self,
        query: str,
        allowed_ids: Optional[Set[str]] = None,
    ) -> List[Tuple[str, float]]:

        n_docs = len(self._doc_tf)
        if n_docs == 0 or self._avgdl <= 0.0:
            return []
        q_tokens = tokenize(query)
        if not q_tokens:
            return []

        scores: List[Tuple[str, float]] = []
        for doc_id, tf in self._doc_tf.items():
            if allowed_ids is not None and doc_id not in allowed_ids:
                continue
            dl = self._doc_len[doc_id]
            score = 0.0
            for term in q_tokens:
                f = tf.get(term, 0)
                if f == 0:
                    continue
                df = self._df.get(term, 0)
                idf = math.log(((n_docs - df + 0.5) / (df + 0.5)) + 1.0)
                denom = f + self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
                score += idf * ((f * (self.k1 + 1.0)) / denom)
            if score > 0.0:
                scores.append((doc_id, score))

        scores.sort(key=lambda item: (-item[1], item[0]))
        return scores


class BaseEmbeddingBackend:

    backend_name: str = "unknown"

    def fit_encode(self, texts: Sequence[str]) -> np.ndarray:
        raise NotImplementedError

    def encode_query(self, query: str) -> np.ndarray:
        raise NotImplementedError


class SentenceTransformerBackend(BaseEmbeddingBackend):

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.backend_name = f"sentence_transformers:{model_name}"
        self._model = SentenceTransformer(model_name)

    def fit_encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        emb = self._model.encode(list(texts), normalize_embeddings=True)
        return np.asarray(emb, dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        emb = self._model.encode([query], normalize_embeddings=True)
        return np.asarray(emb[0], dtype=np.float32)


class TfidfSvdBackend(BaseEmbeddingBackend):

    backend_name: str = "tfidf_svd_fallback"

    def __init__(self, n_components: int = 32) -> None:
        self.n_components = n_components
        self._word_vec: Optional[TfidfVectorizer] = None
        self._char_vec: Optional[TfidfVectorizer] = None
        self._svd: Optional[TruncatedSVD] = None
        self._fitted = False

    def _concat_features(self, texts: Sequence[str], fit: bool) -> Any:
        from scipy.sparse import hstack

        if fit:
            self._word_vec = TfidfVectorizer(
                lowercase=True,
                ngram_range=(1, 2),
                sublinear_tf=True,
                stop_words="english",
                min_df=1,
            )
            self._char_vec = TfidfVectorizer(
                lowercase=True,
                analyzer="char_wb",
                ngram_range=(3, 5),
                sublinear_tf=True,
                min_df=1,
            )
            w_mat = self._word_vec.fit_transform(texts)
            c_mat = self._char_vec.fit_transform(texts)
        else:
            assert self._word_vec is not None and self._char_vec is not None
            w_mat = self._word_vec.transform(texts)
            c_mat = self._char_vec.transform(texts)
        return hstack([w_mat, c_mat]).tocsr()

    def fit_encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            self._fitted = False
            return np.zeros((0, 1), dtype=np.float32)
        mat = self._concat_features(texts, fit=True)
        max_comp = min(self.n_components, mat.shape[0] - 1, mat.shape[1] - 1)
        if max_comp >= 2:
            self._svd = TruncatedSVD(n_components=max_comp, random_state=42)
            dense = self._svd.fit_transform(mat)
        else:
            self._svd = None
            dense = mat.toarray()
        dense = normalize(dense, norm="l2", axis=1)
        self._fitted = True
        return np.asarray(dense, dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        if not self._fitted:
            return np.zeros((1,), dtype=np.float32)
        mat = self._concat_features([query], fit=False)
        if self._svd is not None:
            dense = self._svd.transform(mat)
        else:
            dense = mat.toarray()
        dense = normalize(dense, norm="l2", axis=1)
        return np.asarray(dense[0], dtype=np.float32)


def build_embedding_backend(
    mode: str = "auto",
    model_name: str = "all-MiniLM-L6-v2",
    svd_components: int = 32,
) -> Tuple[BaseEmbeddingBackend, Optional[str]]:

    if mode == "tfidf_svd_fallback":
        return TfidfSvdBackend(n_components=svd_components), None

    if mode in ("auto", "sentence_transformers"):
        try:
            backend = SentenceTransformerBackend(model_name=model_name)
            return backend, None
        except Exception as exc:
            if mode == "sentence_transformers":
                raise RuntimeError(
                    f"SentenceTransformerBackend ({model_name}) failed to load: {exc}"
                ) from exc
            notice = (
                "SentenceTransformers unavailable "
                f"({type(exc).__name__}); using explicitly labeled local "
                "dense fallback 'tfidf_svd_fallback'."
            )
            return TfidfSvdBackend(n_components=svd_components), notice

    raise ValueError(f"Unknown embedding_backend mode: {mode!r}")


class VectorIndex:

    def __init__(self, backend: BaseEmbeddingBackend) -> None:
        self.backend = backend
        self._doc_ids: List[str] = []
        self._matrix: np.ndarray = np.zeros((0, 1), dtype=np.float32)

    @property
    def backend_name(self) -> str:
        return self.backend.backend_name

    @property
    def doc_ids(self) -> Set[str]:
        return set(self._doc_ids)

    def contains(self, doc_id: str) -> bool:
        return doc_id in self._doc_ids

    def rebuild(self, records: Sequence[MemoryRecord], tombstones: AbstractSet[str] = frozenset()) -> None:
        eligible = [
            rec for rec in records
            if is_eligible_for_retrieval(rec) and rec.id not in tombstones
        ]
        self._doc_ids = [rec.id for rec in eligible]
        texts = [
            f"{rec.speaker} about {rec.subject}: {rec.text}"
            for rec in eligible
        ]
        self._matrix = self.backend.fit_encode(texts)

    def remove(self, doc_id: str) -> bool:
        if doc_id not in self._doc_ids:
            return False
        idx = self._doc_ids.index(doc_id)
        self._doc_ids.pop(idx)
        if self._matrix.shape[0] > 0:
            self._matrix = np.delete(self._matrix, idx, axis=0)
        return True

    def search(
        self,
        query: str,
        allowed_ids: Optional[Set[str]] = None,
    ) -> List[Tuple[str, float]]:
        if not self._doc_ids or self._matrix.shape[0] == 0:
            return []
        q_vec = self.backend.encode_query(query)
        if q_vec.shape[0] != self._matrix.shape[1]:
            return []
        sims = self._matrix @ q_vec
        scores: List[Tuple[str, float]] = []
        for idx, doc_id in enumerate(self._doc_ids):
            if allowed_ids is not None and doc_id not in allowed_ids:
                continue
            val = float(sims[idx])
            if val > 0.0:
                scores.append((doc_id, val))
        scores.sort(key=lambda item: (-item[1], item[0]))
        return scores


class HybridRetriever:

    def __init__(
        self,
        store: MemoryStore,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
        rrf_k: int = 60,
        bm25_weight: float = 1.0,
        semantic_weight: float = 1.0,
        embedding_mode: str = "auto",
        st_model_name: str = "all-MiniLM-L6-v2",
        svd_components: int = 32,
    ) -> None:
        self.store = store
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.semantic_weight = semantic_weight
        self.bm25_index = BM25Index(k1=bm25_k1, b=bm25_b)
        backend, notice = build_embedding_backend(
            mode=embedding_mode,
            model_name=st_model_name,
            svd_components=svd_components,
        )
        self.fallback_notice = notice
        self.vector_index = VectorIndex(backend=backend)
        self.rebuild_indexes()

    @property
    def embedding_backend(self) -> str:
        return self.vector_index.backend_name

    def rebuild_indexes(self) -> int:

        tombstones = self.store.get_tombstone_ids()
        active_records = self.store.get_active_records()
        self.bm25_index.rebuild(active_records, tombstones=tombstones)
        self.vector_index.rebuild(active_records, tombstones=tombstones)
        self.store.set_index_state("embedding_backend", self.embedding_backend)
        self.store.set_index_state("active_indexed_count", str(len(self.bm25_index.doc_ids)))
        return len(self.bm25_index.doc_ids)

    def remove_from_indexes(self, memory_id: str) -> Tuple[bool, bool]:

        removed_bm25 = self.bm25_index.remove(memory_id)
        removed_vec = self.vector_index.remove(memory_id)
        self.store.set_index_state("active_indexed_count", str(len(self.bm25_index.doc_ids)))
        return removed_bm25, removed_vec

    def _build_allowed_hits(
        self,
        speaker: Optional[str] = None,
        subject: Optional[str] = None,
        as_of_valid_time: Optional[str] = None,
        as_of_recorded_time: Optional[str] = None,
    ) -> Dict[str, RetrievalHit]:

        active_records = self.store.get_active_records()
        tombstones = self.store.get_tombstone_ids()
        protected_ids = self.store.get_protected_ids()

        valid_cutoff = parse_utc_datetime(as_of_valid_time) if as_of_valid_time else None
        recorded_cutoff = parse_utc_datetime(as_of_recorded_time) if as_of_recorded_time else None
        spk_filter = speaker.lower() if speaker else None
        subj_filter = subject.lower() if subject else None

        hits: Dict[str, RetrievalHit] = {}
        for rec in active_records:

            if (
                not is_eligible_for_retrieval(rec)
                or rec.id in tombstones
                or rec.id in protected_ids
            ):
                continue
            if spk_filter and rec.speaker != spk_filter:
                continue
            if subj_filter and rec.subject != subj_filter:
                continue
            if valid_cutoff and parse_utc_datetime(rec.timestamp) > valid_cutoff:
                continue
            if recorded_cutoff and parse_utc_datetime(rec.effective_recorded_at) > recorded_cutoff:
                continue

            flags = analyze_text_safety(rec.text)
            hits[rec.id] = RetrievalHit(
                id=rec.id,
                timestamp=rec.timestamp,
                recorded_at=rec.effective_recorded_at,
                speaker=rec.speaker,
                subject=rec.subject,
                text=rec.text,
                session_id=rec.session_id,
                embedding_backend=self.embedding_backend,
                flags=flags,
            )
        return hits

    def retrieve_bm25_only(
        self,
        query: str,
        top_k: int = 5,
        speaker: Optional[str] = None,
        subject: Optional[str] = None,
        as_of_valid_time: Optional[str] = None,
        as_of_recorded_time: Optional[str] = None,
    ) -> List[RetrievalHit]:
        hit_map = self._build_allowed_hits(
            speaker=speaker,
            subject=subject,
            as_of_valid_time=as_of_valid_time,
            as_of_recorded_time=as_of_recorded_time,
        )
        allowed = set(hit_map.keys())
        ranked = self.bm25_index.search(query, allowed_ids=allowed)
        results: List[RetrievalHit] = []
        for rank, (doc_id, score) in enumerate(ranked[:top_k], start=1):
            base = hit_map[doc_id]
            results.append(
                base.model_copy(
                    update={
                        "bm25_score": round(score, 6),
                        "bm25_rank": rank,
                        "final_rank": rank,
                        "retrieval_method": "bm25_only",
                    }
                )
            )
        return results

    def retrieve_semantic_only(
        self,
        query: str,
        top_k: int = 5,
        speaker: Optional[str] = None,
        subject: Optional[str] = None,
        as_of_valid_time: Optional[str] = None,
        as_of_recorded_time: Optional[str] = None,
    ) -> List[RetrievalHit]:
        hit_map = self._build_allowed_hits(
            speaker=speaker,
            subject=subject,
            as_of_valid_time=as_of_valid_time,
            as_of_recorded_time=as_of_recorded_time,
        )
        allowed = set(hit_map.keys())
        ranked = self.vector_index.search(query, allowed_ids=allowed)
        results: List[RetrievalHit] = []
        for rank, (doc_id, score) in enumerate(ranked[:top_k], start=1):
            base = hit_map[doc_id]
            results.append(
                base.model_copy(
                    update={
                        "semantic_score": round(score, 6),
                        "semantic_rank": rank,
                        "final_rank": rank,
                        "retrieval_method": "semantic_only",
                    }
                )
            )
        return results

    def retrieve_hybrid(
        self,
        query: str,
        top_k: int = 5,
        speaker: Optional[str] = None,
        subject: Optional[str] = None,
        as_of_valid_time: Optional[str] = None,
        as_of_recorded_time: Optional[str] = None,
    ) -> List[RetrievalHit]:
        hit_map = self._build_allowed_hits(
            speaker=speaker,
            subject=subject,
            as_of_valid_time=as_of_valid_time,
            as_of_recorded_time=as_of_recorded_time,
        )
        allowed = set(hit_map.keys())
        bm25_ranked = self.bm25_index.search(query, allowed_ids=allowed)
        sem_ranked = self.vector_index.search(query, allowed_ids=allowed)
        return fuse_rankings(
            bm25_ranked=bm25_ranked,
            semantic_ranked=sem_ranked,
            hit_lookup=hit_map,
            rrf_k=self.rrf_k,
            bm25_weight=self.bm25_weight,
            semantic_weight=self.semantic_weight,
            top_k=top_k,
        )
