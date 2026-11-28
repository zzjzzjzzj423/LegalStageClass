"""Local BERT tagging and shared concept artifact formats."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

from .util import read_jsonl, write_json, write_jsonl

CONCEPT_SCHEMA_VERSION = 1
ARTICLE_ONLY = "article-only"
ARTICLE_QUERY = "article-query"
CONCEPT_PIPELINES = (ARTICLE_ONLY, ARTICLE_QUERY)

def normalize_vocab(concepts: Sequence[dict[str, str]]) -> list[dict[str, str]]:
    """Assign stable concept ids, dedupe by name, and sort by concept id."""
    seen: dict[str, str] = {}
    for concept in concepts:
        name = str(concept.get("name", "")).strip()
        if not name:
            continue
        seen[name] = str(concept.get("description", "")).strip()
    normalized = [
        {"concept_id": "c_" + hashlib.sha256(name.encode("utf-8")).hexdigest()[:16], "name": name, "description": description}
        for name, description in seen.items()
    ]
    return sorted(normalized, key=lambda concept: concept["concept_id"])


class ConceptTagger:
    model_id: str | None = None

    def tag(self, text: str) -> set[str]:
        raise NotImplementedError

    def tag_batch(self, texts: Sequence[str]) -> list[set[str]]:
        return [self.tag(text) for text in texts]


class BertTagger(ConceptTagger):
    """Lazily loads a fine-tuned transformers model; torch is imported on first use."""

    def __init__(
        self, concepts: Sequence[dict[str, str]], model_dir: Path, *,
        threshold: float | None = 0.5, device: str | None = None, pipeline: str = ARTICLE_ONLY,
    ):
        self.concepts = sorted(concepts, key=lambda concept: concept["concept_id"])
        if not self.concepts:
            raise ValueError("BERT tagger requires a nonempty concept vocabulary")
        self.model_dir = Path(model_dir)
        if not self.model_dir.is_dir():
            raise ValueError(f"BERT model directory does not exist: {self.model_dir}")
        labels_path = self.model_dir / "concept_labels.json"
        metadata = json.loads(labels_path.read_text(encoding="utf-8")) if labels_path.is_file() else {}
        if threshold is None:
            threshold = metadata.get("prediction_threshold", 0.5)
        if not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
            raise ValueError("BERT tag threshold must be between 0 and 1")
        trained_pipeline = metadata.get("pipeline", ARTICLE_ONLY)
        if trained_pipeline != pipeline:
            raise ValueError(f"BERT checkpoint is for {trained_pipeline}, expected {pipeline}: {self.model_dir}")
        saved = metadata.get("concept_ids")
        if saved is not None and saved != [concept["concept_id"] for concept in self.concepts]:
            raise ValueError("tagger concept-label order does not match the loaded vocabulary")
        self.model_id = metadata.get("model_id")
        self.dataset_hash = metadata.get("dataset_hash")
        self.training_query_ids = metadata.get("training_query_ids", [])
        self.max_length = metadata.get("max_length", 512)
        self.threshold = threshold
        self.device = device
        self._loaded = False
        self._tokenizer = None
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            import torch
        except ImportError as exc:
            raise RuntimeError("BertTagger requires torch and transformers") from exc
        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
        self._model = AutoModelForSequenceClassification.from_pretrained(str(self.model_dir), local_files_only=True)
        self._model.to(self.device)
        self._model.eval()
        self._loaded = True

    def tag(self, text: str) -> set[str]:
        return self.tag_batch([text])[0]

    def _probabilities(self, texts: Sequence[str]) -> Any:
        self._ensure_loaded()
        import torch

        inputs = self._tokenizer(list(texts), return_tensors="pt", padding=True, truncation=True, max_length=self.max_length)
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.inference_mode():
            return self._model(**inputs).logits.sigmoid()

    def score_batch(self, texts: Sequence[str]) -> tuple[Any, Any]:
        """Return every label score and the tagger's query representation on CPU."""
        self._ensure_loaded()
        import torch

        inputs = self._tokenizer(list(texts), return_tensors="pt", padding=True, truncation=True, max_length=self.max_length)
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.inference_mode():
            output = self._model.bert(**inputs)
            scores = self._model.classifier(output.pooler_output).sigmoid()
            mask = inputs["attention_mask"].unsqueeze(-1)
            representation = (output.last_hidden_state * mask).sum(1) / mask.sum(1)
        return scores.cpu().numpy(), representation.cpu().numpy()

    def tag_batch(self, texts: Sequence[str]) -> list[set[str]]:
        if not texts:
            return []
        mask = (self._probabilities(texts) >= self.threshold).tolist()
        return [
            {concept["concept_id"] for concept, selected in zip(self.concepts, row, strict=True) if selected}
            for row in mask
        ]

    def predict_batch(self, texts: Sequence[str]) -> list[dict[str, Any]]:
        """Return scored labels, with the best label retained for empty predictions."""
        if not texts:
            return []
        predictions = []
        for scores in self._probabilities(texts).tolist():
            candidates = list(zip(self.concepts, scores, strict=True))
            selected = [(concept, score) for concept, score in candidates if score >= self.threshold]
            used_fallback = not selected
            if used_fallback:
                selected = [max(candidates, key=lambda pair: pair[1])]
            selected.sort(key=lambda pair: pair[1], reverse=True)
            predictions.append({
                "labels": [
                    {"concept_id": concept["concept_id"], "name": concept["name"], "score": score}
                    for concept, score in selected
                ],
                "used_top1_fallback": used_fallback,
            })
        return predictions


def save_concept_vocab(path: Path, concepts: Sequence[dict[str, str]], *, extra: dict[str, Any] | None = None) -> Path:
    write_json(path, {"schema_version": CONCEPT_SCHEMA_VERSION, "concepts": list(concepts), **(extra or {})})
    return path


def load_concept_vocab(path: Path) -> list[dict[str, str]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    concepts = payload.get("concepts")
    if not isinstance(concepts, list):
        raise ValueError(f"{path} has no concepts list")
    return [concept for concept in concepts if isinstance(concept, dict)]


def tag_map_identity(pipeline: str, dataset_hash: str, kind: str, threshold: float, model_id: str | None) -> dict[str, Any]:
    return {
        "pipeline": pipeline, "dataset_hash": dataset_hash, "tagger_kind": kind,
        **({"threshold": threshold, "model_id": model_id} if kind == "bert" else {}),
    }


def save_tag_map(
    path: Path, tag_map: dict[str, Sequence[str] | set[str]], *,
    identity: dict[str, Any] | None = None, predictions: Sequence[dict[str, Any]] | None = None,
) -> Path:
    payload = {"schema_version": CONCEPT_SCHEMA_VERSION, "tags": {str(key): sorted(set(value)) for key, value in tag_map.items()}}
    if identity is not None:
        payload["identity"] = identity
    if predictions is not None:
        payload["predictions"] = list(predictions)
    write_json(path, payload)
    return path


def read_tag_map(path: Path) -> tuple[dict[str, set[str]], dict[str, Any] | None]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    tags = payload.get("tags")
    if not isinstance(tags, dict):
        raise ValueError(f"{path} has no tags map")
    identity = payload.get("identity")
    if "identity" in payload and not isinstance(identity, dict):
        raise ValueError(f"{path} has invalid tag metadata")
    return {str(key): {str(value) for value in values} for key, values in tags.items()}, identity


def load_tag_map(path: Path, *, identity: dict[str, Any] | None = None, require_identity: bool = False) -> dict[str, set[str]]:
    tags, stored_identity = read_tag_map(path)
    if identity is not None and (require_identity or stored_identity is not None) and stored_identity != identity:
        raise ValueError(f"{path} does not match this pipeline, dataset, or tagger; regenerate it with `concepts tag`")
    return tags


def save_weak_labels(path: Path, rows: Sequence[dict[str, Any]]) -> Path:
    write_jsonl(path, rows)
    return path


def load_weak_labels(path: Path, concepts: Sequence[dict[str, str]], pipeline: str) -> list[dict[str, Any]]:
    rows = read_jsonl(path)
    known = {concept["concept_id"] for concept in concepts}
    seen: dict[str, set[str]] = {"article_id": set(), "query_id": set()}
    for index, row in enumerate(rows, 1):
        id_keys = [key for key in seen if isinstance(row, dict) and key in row]
        if len(id_keys) != 1:
            raise ValueError(f"{path}: row {index} needs exactly one article_id or query_id")
        key = id_keys[0]
        row_id, row_text, labels = row[key], row.get("text"), row.get("concepts")
        if not isinstance(row_id, str) or not row_id or row_id in seen[key]:
            raise ValueError(f"{path}: row {index} has an invalid or duplicate {key}")
        if not isinstance(row_text, str) or not row_text.strip():
            raise ValueError(f"{path}: row {index} needs nonempty text")
        if not isinstance(labels, list) or any(not isinstance(label, str) or label not in known for label in labels):
            raise ValueError(f"{path}: row {index} has labels outside the concept vocabulary")
        seen[key].add(row_id)
    if not seen["article_id"] or bool(seen["query_id"]) != (pipeline == ARTICLE_QUERY):
        expected = "article and query labels" if pipeline == ARTICLE_QUERY else "article labels only"
        raise ValueError(f"{path}: {pipeline} requires {expected}")
    return rows
