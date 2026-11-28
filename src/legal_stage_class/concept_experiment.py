"""Independent, minimal legal retrieval experiment arms."""

from __future__ import annotations

import os
import sys
import time
import uuid
from collections import defaultdict
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .experiment import RunOptions
from pathlib import Path
from typing import Any

from .artifacts import write_run
from .concepts import (
    ARTICLE_ONLY, ARTICLE_QUERY, CONCEPT_PIPELINES, BertTagger, ConceptTagger,
    load_concept_vocab, load_tag_map, load_weak_labels, read_tag_map, tag_map_identity,
)
from .data import load_dataset
from .embedding_cache import EmbeddingCache, corpus_cache_identity
from .legacy_jev_cache import JevDecisionCache, post_rerank_cache_identity, pre_route_cache_identity
from .metrics import evaluate
from .providers import LegacyJev as Jev, ProviderLedger, SiliconFlow
from .retrieval import BM25, cosine_topk, rrf, tag_overlap_topk, weighted_rrf


def _make_tagger(options: RunOptions, concepts: list[dict[str, str]]) -> ConceptTagger:
    if options.tagger_kind != "bert" or options.bert_model_dir is None:
        raise ValueError("during_tagging requires a local BERT model directory")
    return BertTagger(concepts, options.bert_model_dir, threshold=options.tag_threshold, pipeline=options.concept_pipeline)


def _qrel_map(rows: list[dict[str, Any]]) -> dict[str, set[str]]:
    output: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        if float(row.get("relevance", 1)) > 0:
            output[str(row["query_id"])].add(str(row["article_id"]))
    return output


def _select_laws(scores: dict[str, float], threshold: float, minimum: int, maximum: int) -> list[str]:
    ordered = sorted(scores, key=lambda law_id: (-scores[law_id], law_id))
    selected = [law_id for law_id in ordered if scores[law_id] >= threshold][:maximum]
    if len(selected) < minimum:
        selected = ordered[:minimum]
    return selected[:maximum]


class ExperimentRunner:
    def __init__(self) -> None:
        # This cache exists only for one process (not on disk). It lets the
        # three independent acceptance arms use the same frozen corpus index.
        self._corpus_vectors: dict[str, list[list[float]]] = {}

    def run(self, dataset_path: Path, options: RunOptions) -> Path:
        if options.strategy not in {"jev_pre_route", "jev_post_rerank", "during_tagging"}:
            raise ValueError("strategy must be jev_pre_route, jev_post_rerank, or during_tagging")
        if options.min_laws < 1 or options.max_laws < options.min_laws:
            raise ValueError("route law bounds must satisfy 1 <= min_laws <= max_laws")
        saved_tags = options.article_weak_labels_path is not None or options.query_tags_path is not None
        if saved_tags and (
            options.strategy != "during_tagging"
            or options.article_weak_labels_path is None
            or options.query_tags_path is None
            or options.article_tags_path is not None
            or options.bert_model_dir is not None
        ):
            raise ValueError("saved tag retrieval requires during_tagging with both article weak labels and query tags")
        dataset = load_dataset(dataset_path)
        query_by_id = {row["query_id"]: row for row in dataset["queries"]}
        missing = set(options.query_ids) - set(query_by_id)
        if missing:
            raise ValueError(f"unknown query ids: {sorted(missing)}")
        queries = [query_by_id[query_id] for query_id in options.query_ids]
        print(f"[run] {options.strategy}: {len(queries)} queries; loading BM25 and Dense index", file=sys.stderr, flush=True)
        ledger = ProviderLedger()
        jev_cache = JevDecisionCache(options.cache_root)
        allowed: dict[str, set[str]] = {}
        route_info: dict[str, Any] = {}
        route_elapsed_ms: dict[str, float] = {}
        jev_cache_sources: dict[str, dict[str, str]] = {"pre_route": {}, "post_rerank": {}}
        query_ledger: dict[str, list[dict[str, Any]]] = {row["query_id"]: [] for row in queries}
        if options.strategy == "jev_pre_route":
            # Delay provider construction until a miss: a fully cached rerun
            # must not need an API key or make a remote request.
            jev: Jev | None = None
            # Full STARD runs are cost-calibrated before scoring the remaining queries.
            calibration = queries[: min(10, len(queries))] if len(queries) > 10 else []
            scored: dict[str, dict[str, float]] = {}
            for query in calibration:
                query_id = query["query_id"]
                cache_key, cache_identity = pre_route_cache_identity(query["text"], dataset["laws"], options.jev_batch_size)
                cached = jev_cache.load_pre_scores(cache_key, cache_identity, [law["law_id"] for law in dataset["laws"]])
                if cached is not None:
                    scored[query_id] = cached
                    jev_cache_sources["pre_route"][query_id] = "disk_cache"
                    route_elapsed_ms[query_id] = 0.0
                else:
                    route_start = time.perf_counter()
                    ledger_start = len(ledger.entries)
                    if jev is None:
                        jev = Jev(ledger)
                    scored[query_id] = jev.route_laws(query["text"], dataset["laws"], options.jev_batch_size)
                    route_elapsed_ms[query_id] = (time.perf_counter() - route_start) * 1000
                    query_ledger[query_id].extend(ledger.entries[ledger_start:])
                    jev_cache.store_pre_scores(cache_key, cache_identity, scored[query_id])
                    jev_cache_sources["pre_route"][query_id] = "live"
            if calibration:
                known = ledger.known_cost
                reserved_per_judgment = float(os.environ.get("TYPESAFE_JEV_RESERVED_USD_PER_JUDGMENT", "0.00003"))
                predicted = known / len(calibration) * len(queries) if known else reserved_per_judgment * len(dataset["laws"]) * len(queries)
                if predicted > options.pre_cost_ceiling_usd:
                    raise RuntimeError(f"PRE calibration predicts ${predicted:.4f}, above ${options.pre_cost_ceiling_usd:.2f}; refusing full run")
                route_info["pre_calibration"] = {"query_count": len(calibration), "predicted_cost_usd": predicted, "ceiling_usd": options.pre_cost_ceiling_usd, "cost_basis": "provider_usage" if known else "reserved_per_judgment"}
            for query in queries:
                query_id = query["query_id"]
                if query_id in scored:
                    scores = scored[query_id]
                else:
                    cache_key, cache_identity = pre_route_cache_identity(query["text"], dataset["laws"], options.jev_batch_size)
                    cached = jev_cache.load_pre_scores(cache_key, cache_identity, [law["law_id"] for law in dataset["laws"]])
                    if cached is not None:
                        scores = cached
                        route_elapsed_ms[query_id] = 0.0
                        jev_cache_sources["pre_route"][query_id] = "disk_cache"
                    else:
                        route_start = time.perf_counter()
                        ledger_start = len(ledger.entries)
                        if jev is None:
                            jev = Jev(ledger)
                        scores = jev.route_laws(query["text"], dataset["laws"], options.jev_batch_size)
                        route_elapsed_ms[query_id] = (time.perf_counter() - route_start) * 1000
                        query_ledger[query_id].extend(ledger.entries[ledger_start:])
                        jev_cache.store_pre_scores(cache_key, cache_identity, scores)
                        jev_cache_sources["pre_route"][query_id] = "live"
                law_ids = _select_laws(scores, options.route_threshold, options.min_laws, options.max_laws)
                article_ids = set()
                for law in dataset["laws"]:
                    if law["law_id"] in law_ids:
                        article_ids.update(law["article_ids"])
                allowed[query_id] = article_ids
                route_info[query_id] = {"selected_law_ids": law_ids, "selected_law_scores": {law_id: scores[law_id] for law_id in law_ids}, "allowed_article_count": len(article_ids)}

        article_tags: dict[str, set[str]] = {}
        saved_query_tags: dict[str, set[str]] = {}
        tagger: ConceptTagger | None = None
        model_id: str | None = None
        tag_threshold: float | None = options.tag_threshold
        tag_cache_sources: dict[str, str] = {}
        tag_inputs: dict[str, str] = {}
        if options.strategy == "during_tagging":
            if options.concept_vocab_path is None:
                raise ValueError("during_tagging requires a concept vocabulary")
            if options.concept_pipeline not in CONCEPT_PIPELINES:
                raise ValueError(f"unknown concept pipeline: {options.concept_pipeline}")
            concepts = load_concept_vocab(options.concept_vocab_path)
            if options.article_weak_labels_path is not None and options.query_tags_path is not None:
                label_rows = load_weak_labels(options.article_weak_labels_path, concepts, ARTICLE_ONLY)
                article_texts = {row["article_id"]: f"{row['name']}\n{row['content']}" for row in dataset["corpus"]}
                if len(label_rows) != len(article_texts) or any(
                    article_texts.get(row["article_id"]) != row["text"] for row in label_rows
                ):
                    raise ValueError("article weak labels must cover the complete corpus and match its text")
                article_tags = {row["article_id"]: set(row["concepts"]) for row in label_rows}
                saved_query_tags, metadata = read_tag_map(options.query_tags_path)
                expected = {"dataset_hash": dataset["dataset_hash"], "kind": "queries", "split": "final", "pipeline": options.concept_pipeline}
                if metadata is None or any(metadata.get(key) != value for key, value in expected.items()):
                    raise ValueError("query tags must come from final predictions for this dataset and pipeline")
                final_ids = set(dataset["splits"]["final"])
                if not set(options.query_ids) <= saved_query_tags.keys() or not saved_query_tags.keys() <= final_ids:
                    raise ValueError("query tags must cover the requested final queries")
                concept_ids = {concept["concept_id"] for concept in concepts}
                if any(not tags or not tags <= concept_ids for tags in saved_query_tags.values()):
                    raise ValueError("saved queries must have nonempty tags from the supplied vocabulary")
                if not set(options.query_ids) <= _qrel_map(dataset["qrels"]).keys():
                    raise ValueError("some requested final queries have no reference articles")
                model_id = metadata.get("model_id")
                tag_threshold = metadata.get("threshold")
                tag_cache_sources = {"article_tags": "weak_labels", "query_tags": "saved_predictions"}
                tag_inputs = {
                    "article_weak_labels": str(options.article_weak_labels_path.resolve()),
                    "query_tags": str(options.query_tags_path.resolve()),
                }
            else:
                if options.article_tags_path is None:
                    raise ValueError("during_tagging requires article_tags_path")
                tagger = _make_tagger(options, concepts)
                model_id = getattr(tagger, "model_id", None)
                identity = tag_map_identity(options.concept_pipeline, dataset["dataset_hash"], options.tagger_kind, options.tag_threshold, model_id)
                require_identity = options.concept_pipeline == ARTICLE_QUERY or model_id is not None
                article_tags = load_tag_map(options.article_tags_path, identity={**identity, "kind": "articles"}, require_identity=require_identity)
                if require_identity and article_tags.keys() != {article["article_id"] for article in dataset["corpus"]}:
                    raise ValueError("article tags must cover the full dataset corpus; regenerate them with `concepts tag`")
                tag_cache_sources = {"article_tags": "disk_cache", "query_tags": "live_inference"}

        bm25 = BM25(dataset["corpus"])
        siliconflow = SiliconFlow(ledger)
        cache_key, cache_identity = corpus_cache_identity(
            dataset["dataset_hash"], dataset["corpus"], endpoint=siliconflow.endpoint, model=siliconflow.model,
        )
        cache = EmbeddingCache(options.cache_root)
        corpus_vectors = self._corpus_vectors.get(cache_key)
        memory_hit = corpus_vectors is not None
        if corpus_vectors is None:
            corpus_vectors = cache.load(cache_key, cache_identity, len(dataset["corpus"]))
        disk_hit = corpus_vectors is not None and not memory_hit
        if corpus_vectors is None:
            corpus_start = time.perf_counter()
            corpus_vectors = siliconflow.embed([f"{row['name']}\n{row['content']}" for row in dataset["corpus"]], "dense_corpus_embedding")
            corpus_embedding_ms = (time.perf_counter() - corpus_start) * 1000
            cache.store(cache_key, cache_identity, corpus_vectors)
            self._corpus_vectors[cache_key] = corpus_vectors
            corpus_embedding_source = "live"
        else:
            self._corpus_vectors[cache_key] = corpus_vectors
            corpus_embedding_ms = 0.0
            corpus_embedding_source = "disk_cache" if disk_hit else "in_memory_reuse"
            print("[run] reusing cached corpus embeddings", file=sys.stderr, flush=True)
        article_by_id = {row["article_id"]: row for row in dataset["corpus"]}
        rankings_rows: list[dict[str, Any]] = []
        latency_rows: list[dict[str, Any]] = []
        ranking_ids: dict[str, list[str]] = {}
        shortlists: dict[str, list[str]] = {}
        for query_number, query in enumerate(queries, 1):
            query_id = query["query_id"]
            print(f"[run] {options.strategy}: query {query_number}/{len(queries)} (id={query_id})", file=sys.stderr, flush=True)
            query_start = time.perf_counter()
            ledger_start = len(ledger.entries)
            vector = siliconflow.embed([query["text"]], "dense_query_embedding")[0]
            permitted = allowed.get(query_id)
            bm25_ranking = bm25.topk(query["text"], options.candidate_k, permitted)
            dense_ranking = cosine_topk(vector, dataset["corpus"], corpus_vectors, options.candidate_k, permitted)
            tag_metadata: dict[str, Any] = {}
            if options.strategy == "during_tagging":
                if saved_tags:
                    query_tags = saved_query_tags[query_id]
                else:
                    assert tagger is not None
                    query_tags = tagger.tag(query["text"])
                tag_ranking = tag_overlap_topk(query_tags, article_tags, options.candidate_k, permitted)
                fused = weighted_rrf([bm25_ranking, dense_ranking, tag_ranking], list(options.tag_weights), options.top_k, options.rrf_constant)
                tag_metadata = {"query_concepts": sorted(query_tags), "tag_overlap_candidate_count": len(tag_ranking)}
            else:
                fused = rrf([bm25_ranking, dense_ranking], options.top_k, options.rrf_constant)
            shortlist = [article_id for article_id, _ in fused]
            shortlists[query_id] = shortlist
            post_metadata: dict[str, Any] = {}
            if options.strategy == "jev_post_rerank":
                before_post = time.perf_counter()
                candidates = [article_by_id[article_id] for article_id in shortlist]
                post_cache_key, post_cache_identity = post_rerank_cache_identity(query["text"], candidates)
                cached_post = jev_cache.load_post_rerank(post_cache_key, post_cache_identity, shortlist)
                if cached_post is not None:
                    reranked, post_metadata = cached_post
                    jev_cache_sources["post_rerank"][query_id] = "disk_cache"
                else:
                    reranked, post_metadata = Jev(ledger).rerank(query["text"], candidates)
                    jev_cache.store_post_rerank(post_cache_key, post_cache_identity, reranked, post_metadata)
                    jev_cache_sources["post_rerank"][query_id] = "live"
                final = reranked[: options.top_k]
                post_metadata["incremental_jev_post_ms"] = round((time.perf_counter() - before_post) * 1000, 3)
            else:
                final = fused
            query_ledger[query_id].extend(ledger.entries[ledger_start:])
            bm25_rank = {article_id: rank for rank, (article_id, _) in enumerate(bm25_ranking, 1)}
            dense_rank = {article_id: rank for rank, (article_id, _) in enumerate(dense_ranking, 1)}
            ranking_ids[query_id] = [article_id for article_id, _ in final]
            rankings_rows.append({
                "query_id": query_id, "strategy": options.strategy, "query": query["text"],
                "shortlist_article_ids": shortlist, "ranking": [
                    {"rank": rank, "article_id": article_id, "score": score, "bm25_rank": bm25_rank.get(article_id), "dense_rank": dense_rank.get(article_id)}
                    for rank, (article_id, score) in enumerate(final, 1)
                ],
                **({"pre_route": route_info[query_id]} if options.strategy == "jev_pre_route" else {}),
                **({"post_rerank": post_metadata} if options.strategy == "jev_post_rerank" else {}),
                **({"tagging": tag_metadata} if options.strategy == "during_tagging" else {}),
            })
            query_costs = [entry["cost_usd"] for entry in query_ledger[query_id]]
            latency_rows.append({
                "query_id": query_id, "strategy": options.strategy,
                "query_to_final_topk_ms": round(route_elapsed_ms.get(query_id, 0.0) + (time.perf_counter() - query_start) * 1000, 3),
                "cost_usd": round(sum(float(cost or 0.0) for cost in query_costs), 8) if query_costs else 0.0,
                "cost_status": "reserved_or_estimated",
                **({"incremental_jev_post_ms": post_metadata["incremental_jev_post_ms"]} if options.strategy == "jev_post_rerank" else {}),
            })
        routed = allowed if options.strategy == "jev_pre_route" else None
        metrics = evaluate(ranking_ids, _qrel_map(dataset["qrels"]), shortlist=shortlists if options.strategy == "jev_post_rerank" else None, file_allowed=routed)
        if routed is not None:
            metrics["routing_retention"] = metrics["file_retention"]
        if "shortlist_recall" in metrics:
            metrics["shortlist_recall_at_10"] = metrics["shortlist_recall"]
        metrics["known_provider_cost_usd"] = ledger.known_cost
        metrics["corpus_dense_embedding_ms"] = round(corpus_embedding_ms, 3)
        metrics["corpus_embedding_source"] = corpus_embedding_source
        return write_run(options.run_root, options.run_id, manifest={
            "run_id": options.run_id, "strategy": options.strategy, "dataset_hash": dataset["dataset_hash"],
            "query_ids": options.query_ids, "parameters": {
                "bm25_top_k": options.candidate_k, "dense_top_k": options.candidate_k, "rrf_constant": options.rrf_constant,
                "final_top_k": options.top_k, "route_threshold": options.route_threshold, "min_laws": options.min_laws, "max_laws": options.max_laws,
                "tag_weights": list(options.tag_weights), "tagger_kind": options.tagger_kind, "tag_threshold": tag_threshold,
                **({"concept_pipeline": options.concept_pipeline, "tag_model_id": model_id} if options.strategy == "during_tagging" else {}),
            }, "route_info": route_info, "provider_cost_usd": ledger.known_cost, "corpus_embedding_source": corpus_embedding_source,
            "corpus_embedding_cache_key": cache_key,
            "jev_decision_cache_sources": jev_cache_sources,
            "tag_cache_sources": tag_cache_sources,
            **({"tag_inputs": tag_inputs} if saved_tags else {}),
        }, rankings=rankings_rows, metrics=metrics, latency_cost=latency_rows, provider_ledger=ledger.entries)
