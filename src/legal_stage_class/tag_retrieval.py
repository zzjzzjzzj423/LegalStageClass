"""Train a relevance-aware legal label route without external embeddings."""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict

import numpy as np
from scipy import sparse
from scipy.linalg import solve
from sklearn.feature_extraction.text import TfidfVectorizer


def normalize(text: str) -> str:
    return re.sub(r"[^\w\u4e00-\u9fff]+|_", "", unicodedata.normalize("NFKC", text).lower().replace("\\n", ""))


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def _peak(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(x.max(axis=1, keepdims=True), 1e-8)


def _positive(x: np.ndarray, floor: float = 0.0) -> np.ndarray:
    return np.maximum(x - floor, 0.0)


def _as_matrix(rows: list[dict[int, float]], columns: int) -> sparse.csr_matrix:
    offsets = [0]
    indices, values = [], []
    for row in rows:
        for j, value in sorted(row.items()):
            indices.append(j)
            values.append(value)
        offsets.append(len(indices))
    return sparse.csr_matrix((np.asarray(values, dtype=np.float32), indices, offsets), shape=(len(rows), columns))


class LabelEvidence:
    """Distinguish literal clause evidence from labels inherited from a document title."""

    def __init__(self, concepts: list[dict[str, str]], kinds: dict[str, str], taxonomy: dict, extra_rules: dict[str, str]):
        self.ids = [row["concept_id"] for row in concepts]
        self.names = [row["name"] for row in concepts]
        self.columns = {cid: i for i, cid in enumerate(self.ids)}
        self.kind = np.array([kinds[cid] for cid in self.ids])
        self.group = {k: self.kind == k for k in sorted(set(self.kind))}
        self.by_prefix = defaultdict(list)
        for i, name in enumerate(self.names):
            if self.kind[i] == "detail":
                words = taxonomy.get(name, (None, set()))[1]
                # A joined concept name is still useful when it appears literally.
                words = set(words) | {name}
            elif self.kind[i] == "scope":
                full = name.removeprefix("法规：")
                words = {full, full.removeprefix("中华人民共和国")}
                words = {w for w in words if len(w) >= 4}
            else:
                continue
            for term in sorted({normalize(w) for w in words if len(normalize(w)) >= 2}):
                self.by_prefix[term[:2]].append((term, i))
        self.regex = [(i, re.compile(extra_rules[name])) for i, name in enumerate(self.names) if name in extra_rules]

    def match(self, text: str) -> dict[int, int]:
        body = normalize(text)
        matches = {}
        for i in range(len(body) - 1):
            for term, j in self.by_prefix.get(body[i:i+2], ()):
                if len(term) > matches.get(j, 0) and body.startswith(term, i):
                    matches[j] = len(term)
        for j, pattern in self.regex:
            hit = pattern.search(body)
            if hit:
                matches[j] = max(matches.get(j, 0), len(hit.group()))
        return matches

    def index(self, corpus: list[dict[str, str]], article_tags: dict[str, set[str]], laws: dict[str, str]):
        titles = {key: self.match(title) for key, title in laws.items()}
        original, cleaned = [], []
        title_only = 0
        for row in corpus:
            active = {self.columns[c]: 1.0 for c in article_tags[row["article_id"]]}
            body = self.match(row["content"])
            title = titles[row["law_id"]]
            weights = {}
            for j in active:
                if self.kind[j] != "detail":
                    weights[j] = 1.0
                elif j in body:
                    weights[j] = 0.75 + 0.25 * min(body[j] / 5, 1)
                elif j in title:
                    weights[j] = 0.12
                    title_only += 1
                else:
                    # Keep non-literal training-pair review additions.
                    weights[j] = 0.80
            original.append(active)
            cleaned.append(weights)
        return _as_matrix(original, len(self.ids)), _as_matrix(cleaned, len(self.ids)), title_only

    def query_aliases(self, texts: list[str]) -> np.ndarray:
        scores = np.zeros((len(texts), len(self.ids)), dtype=np.float32)
        for i, text in enumerate(texts):
            for j, length in self.match(text).items():
                scores[i, j] = 1.0 if self.kind[j] == "scope" else min(0.85, 0.45 + 0.10 * length)
        return scores


class _LabelDecoder:
    """Learn and combine fine, statute, and provision labels from training pairs."""

    def __init__(
        self, weak_labels: list[set[str]], kernel: np.ndarray,
        relevance: list[set[str]], evidence: LabelEvidence, article_ids: list[str],
        articles: sparse.csr_matrix,
    ):
        self.evidence = evidence
        self.document_columns = {aid: i for i, aid in enumerate(article_ids)}
        self.seen_articles = sorted({aid for pair in relevance for aid in pair}, key=self.document_columns.__getitem__)
        self.leaf_columns = np.array([self.document_columns[aid] for aid in self.seen_articles])
        leaf_id = {aid: i for i, aid in enumerate(self.seen_articles)}
        self.leaves = _as_matrix([{leaf_id[aid]: 1.0 / len(rel)**0.5 for aid in rel} for rel in relevance], len(leaf_id))
        self.targets = np.zeros((len(weak_labels), len(evidence.ids)), dtype=np.float32)
        for i, (tags, rel) in enumerate(zip(weak_labels, relevance, strict=True)):
            if rel:
                article_concepts = articles[[self.document_columns[aid] for aid in sorted(rel)]].mean(axis=0)
                self.targets[i] = np.asarray(article_concepts).ravel()
            for tag in tags:
                j = evidence.columns[tag]
                if evidence.kind[j] != "scope":
                    self.targets[i, j] = max(self.targets[i, j], 0.65)
        self.train_prior = self.targets.mean(axis=0)
        joined = np.column_stack((self.targets, self.leaves.toarray())).astype(np.float32)
        self.target_mean = joined.mean(axis=0)
        kernel.flat[::len(weak_labels) + 1] += 0.22
        self.coefficients = solve(kernel, joined - self.target_mean, assume_a="pos", check_finite=True)

    def _decode(self, weights: np.ndarray, kernel: np.ndarray, neighbor_strength: np.ndarray) -> dict[str, np.ndarray]:
        alpha = kernel @ self.coefficients + self.target_mean
        n = len(self.evidence.ids)
        nearest_leaf = np.asarray(self.leaves.T @ weights.T).T
        return {
            "neighbors": weights @ self.targets,
            "ridge": _positive(alpha[:, :n]),
            "leaf": 0.65 * nearest_leaf + 0.35 * _positive(alpha[:, n:]),
            "neighbor_strength": neighbor_strength,
        }


class LearnedLabelDecoder(_LabelDecoder):
    """Find similar training queries by text and BERT representations."""

    def __init__(
        self, texts: list[str], bert_vectors: np.ndarray, weak_labels: list[set[str]],
        relevance: list[set[str]], evidence: LabelEvidence, article_ids: list[str],
        articles: sparse.csr_matrix,
    ):
        self.vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=1,
                                          sublinear_tf=True, dtype=np.float32)
        self.train_text = self.vectorizer.fit_transform([normalize(t) for t in texts])
        self.center = bert_vectors.mean(axis=0, keepdims=True)
        self.train_semantic = _unit(bert_vectors - self.center)
        kernel = self.kernel((self.train_text @ self.train_text.T).toarray(),
                             self.train_semantic @ self.train_semantic.T)
        super().__init__(weak_labels, kernel, relevance, evidence, article_ids, articles)

    @staticmethod
    def kernel(text: np.ndarray, semantic: np.ndarray) -> np.ndarray:
        return 0.52 * np.exp(3.0 * (text - 1.0)) + 0.48 * np.exp(3.0 * (semantic - 1.0))

    def predict(self, texts: list[str], bert_vectors: np.ndarray) -> dict[str, np.ndarray]:
        char = (self.vectorizer.transform([normalize(t) for t in texts]) @ self.train_text.T).toarray()
        semantic = _unit(bert_vectors - self.center) @ self.train_semantic.T
        similarities = 0.55 * char + 0.45 * semantic
        weights = np.zeros_like(similarities)
        best = np.argsort(-similarities, axis=1, kind="stable")[:, :24]
        selected = np.take_along_axis(similarities, best, axis=1)
        # The mixed lexical and semantic signal only transfers nearby train labels.
        raw = np.exp(14.0 * (selected - selected[:, :1]))
        np.put_along_axis(weights, best, raw / raw.sum(axis=1, keepdims=True), axis=1)
        return self._decode(weights, self.kernel(char, semantic), np.clip((selected[:, 0] - 0.10) / 0.60, 0.0, 1.0))


class TagOverlapLabelDecoder(_LabelDecoder):
    """Find similar training queries by the number of shared concept labels."""

    def __init__(
        self, weak_labels: list[set[str]], relevance: list[set[str]], evidence: LabelEvidence,
        article_ids: list[str], articles: sparse.csr_matrix,
    ):
        self.train_labels = self._label_matrix(weak_labels, evidence)
        kernel = (self.train_labels @ self.train_labels.T).toarray()
        super().__init__(weak_labels, kernel, relevance, evidence, article_ids, articles)

    @staticmethod
    def _label_matrix(labels: list[set[str]], evidence: LabelEvidence) -> sparse.csr_matrix:
        return _as_matrix([{evidence.columns[cid]: 1.0 for cid in tags} for tags in labels], len(evidence.ids))

    def predict(self, query_labels: list[set[str]]) -> dict[str, np.ndarray]:
        query_matrix = self._label_matrix(query_labels, self.evidence)
        overlap = (query_matrix @ self.train_labels.T).toarray()
        best = np.argsort(-overlap, axis=1, kind="stable")[:, :24]
        counts = np.take_along_axis(overlap, best, axis=1)
        weights = np.zeros_like(overlap)
        np.put_along_axis(weights, best, counts / np.maximum(counts.sum(axis=1, keepdims=True), 1.0), axis=1)
        strongest = counts[:, 0]
        result = self._decode(weights, overlap, np.minimum(strongest / 3, 1.0))
        # A zero-overlap query cannot transfer a training-pair prior.
        for key in ("neighbors", "ridge", "leaf"):
            result[key][strongest == 0] = 0.0
        result["neighbor_indices"] = best
        result["neighbor_overlap_counts"] = counts.astype(int)
        return result


class LabelRanker:
    """Rank by explicit label evidence, with separate broad and fine label weights."""

    def __init__(self, evidence: LabelEvidence, original: sparse.csr_matrix, cleaned: sparse.csr_matrix, article_ids: list[str]):
        self.evidence = evidence
        self.original, self.cleaned = original, cleaned
        self.ids = np.array(article_ids)
        order = np.argsort(self.ids)
        self.tie_rank = np.empty(len(self.ids), dtype=int)
        self.tie_rank[order] = np.arange(len(self.ids))
        df = np.bincount(original.indices, minlength=original.shape[1])
        self.idf = (np.log1p((len(self.ids) + 1) / (df + 1)) / 5.0).clip(0.30, 1.45).astype(np.float32)
        self.length = {clean: np.asarray(matrix[:, evidence.group["detail"]].sum(axis=1)).ravel()
                       for clean, matrix in ((False, original), (True, cleaned))}

    def query_weights(
        self, probabilities: np.ndarray, aliases: np.ndarray, predicted: dict[str, np.ndarray], *,
        mode: str, idf_power: float,
    ) -> dict[str, np.ndarray]:
        v = self.evidence
        if mode == "bert":
            signal = _positive(probabilities, 0.10) ** 2
        elif mode == "hybrid":
            bert = _positive(probabilities, 0.08) ** 1.5
            transferred = 0.50 * predicted["neighbors"] + 0.50 * predicted["ridge"]
            signal = np.maximum(0.50 * bert + 0.50 * _positive(transferred, 0.04) ** 1.35, 0.72 * aliases)
        elif mode == "learned":
            transferred = 0.50 * predicted["neighbors"] + 0.50 * predicted["ridge"]
            signal = np.maximum(_positive(transferred, 0.025) ** 1.5, 0.42 * aliases)
        else:
            raise ValueError(f"unknown query label decoder: {mode}")
        out = {}
        for name, columns in v.group.items():
            weights = signal[:, columns].copy()
            if name == "scope":
                # A statute is inferred from relevant training articles or an explicit title mention.
                scope = 0.45 * predicted["neighbors"][:, columns] + 0.55 * predicted["ridge"][:, columns]
                weights = np.maximum(_positive(scope, 0.025) ** 1.5, aliases[:, columns])
            keep = 16 if name == "detail" else 8 if name == "scope" else 5
            if weights.shape[1] > keep:
                selected = np.argsort(-weights, axis=1, kind="stable")[:, :keep]
                top = np.zeros_like(weights)
                np.put_along_axis(top, selected, np.take_along_axis(weights, selected, axis=1), axis=1)
                weights = top
            weights *= self.idf[columns] ** idf_power
            out[name] = weights
        return out

    def channels(
        self, probabilities: np.ndarray, aliases: np.ndarray, predicted: dict[str, np.ndarray], *,
        mode: str, clean: bool, idf_power: float, length_penalty: float,
    ) -> dict[str, np.ndarray]:
        matrix = self.cleaned if clean else self.original
        out = {}
        for name, weights in self.query_weights(probabilities, aliases, predicted, mode=mode, idf_power=idf_power).items():
            columns = self.evidence.group[name]
            scores = np.asarray(matrix[:, columns] @ weights.T).T
            if name == "detail":
                scores /= (1.0 + self.length[clean][None, :]) ** length_penalty
            out[name] = _peak(scores)
        return out

    def compose(self, channels: dict[str, np.ndarray], predicted: dict[str, np.ndarray], leaves: np.ndarray,
                *, fine: float, scope: float, leaf: float, topic: float = 0.10, facet: float = 0.05) -> np.ndarray:
        scores = fine * channels["detail"] + topic * channels["topic"] + facet * channels["facet"]
        # Scope contributes more when the clause itself also matches a fine label.
        scores += scope * channels["scope"] * (0.55 + 0.45 * channels["detail"])
        if leaf:
            confidence = 0.4 + 0.6 * predicted["neighbor_strength"][:, None]
            scores[:, leaves] += leaf * confidence * _peak(predicted["leaf"])
        return scores

    def topk(self, scores: np.ndarray, k: int) -> list[list[tuple[str, float]]]:
        if k <= 0:
            raise ValueError("k must be positive")
        k = min(k, len(self.ids))
        if not k:
            return [[] for _ in scores]
        results = []
        for row in scores:
            floor = np.partition(row, -k)[-k]
            selected = np.flatnonzero(row > floor)
            if floor > 0.0 and len(selected) < k:
                equal = np.flatnonzero(row == floor)
                selected = np.concatenate((selected, equal[np.argsort(self.tie_rank[equal])[:k - len(selected)]]))
            ordered = selected[np.lexsort((self.tie_rank[selected], -row[selected]))]
            results.append([(self.ids[i].item(), float(row[i])) for i in ordered if row[i] > 0.0])
        return results
