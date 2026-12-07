"""Replay PRE with 1, 2 and 3 files using the archived file scores."""

import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from candidate_coverage import CACHE, RECORD, frozen_run, read_json
from data.processed.prepare_stard import load_dataset
from legal_stage_class.embedding_cache import EmbeddingCache, corpus_cache_identity
from legal_stage_class.metrics import evaluate
from legal_stage_class.navigation import LocalBgeNavigator
from legal_stage_class.retrieval import BM25, cosine_topk, rrf
from legal_stage_class.util import write_json


def main():
    ids = read_json(Path("configs/stard_final_308_v6.json"))["query_ids"]
    build = read_json(RECORD / "corpus-build.json")
    dataset = load_dataset(Path("data/processed/stard") / build["dataset_hash"])
    archived = frozen_run("jev_pre_route", ids, build)
    corpus = dataset["corpus"]
    cache_key, identity = corpus_cache_identity(
        dataset["dataset_hash"], corpus, endpoint="local://transformers",
        model=build["model"], provider="local_bge",
    )
    assert cache_key == build["cache_key"]
    vectors = EmbeddingCache(CACHE).load(cache_key, identity, len(corpus))
    assert vectors is not None
    bm25 = BM25(corpus)
    navigator = LocalBgeNavigator(Path("data/processed/file_domains.jsonl"), build["model"], dataset["laws"])
    query_vectors = navigator.embed([row["query"] for row in archived], "PRE diagnostic queries")
    gold = defaultdict(set)
    for row in dataset["qrels"]:
        if row["relevance"] > 0:
            gold[row["query_id"]].add(row["article_id"])
    law_articles = {}
    for law in dataset["laws"]:
        law_articles[law["law_id"]] = set(law["article_ids"])

    widths = (1, 2, 3)
    results = []
    top_by_width = defaultdict(dict)
    for index, (row, vector) in enumerate(zip(archived, query_vectors, strict=True)):
        q = row["query_id"]
        probabilities = row["file_selection"]["probabilities"]
        laws = sorted(probabilities, key=lambda law: (-probabilities[law], law))[:3]
        assert laws[:2] == row["file_selection"]["selected_law_ids"]
        result = {"query_id": q, "widths": {}, "expansions": {}}
        allowed_by_width = {}
        for width in widths:
            allowed_by_width[width] = set().union(*(law_articles[law] for law in laws[:width]))

        offset = index % len(widths)
        for width in widths[offset:] + widths[:offset]:
            allowed = allowed_by_width[width]
            start = perf_counter()
            lexical = bm25.topk(row["query"], len(allowed), allowed)
            lexical_done = perf_counter()
            dense = cosine_topk(vector, corpus, vectors, len(allowed), allowed)
            dense_done = perf_counter()
            top = [article for article, _ in rrf([lexical, dense], 10, 60)]
            fusion_done = perf_counter()
            top_by_width[width][q] = top
            result["widths"][width] = {
                "article_count": len(allowed), "top10": top,
                "bm25_ms": (lexical_done - start) * 1000,
                "dense_ms": (dense_done - lexical_done) * 1000,
                "rrf_ms": (fusion_done - dense_done) * 1000,
                "retrieval_ms": (fusion_done - start) * 1000,
            }
        assert top_by_width[2][q] == [rank["article_id"] for rank in row["ranking"]], q
        for earlier, later in ((1, 2), (2, 3)):
            added = allowed_by_width[later] - allowed_by_width[earlier]
            before = set(top_by_width[earlier][q])
            after = set(top_by_width[later][q])
            result["expansions"][f"{earlier}_to_{later}"] = {
                "added_articles": len(added),
                "added_gold_candidates": len(added & gold[q]),
                "added_gold_in_top10": len(added & after & gold[q]),
                "gold_gained_in_top10": len((after - before) & gold[q]),
                "gold_lost_from_top10": len((before - after) & gold[q]),
            }
        results.append(result)
        if (index + 1) % 25 == 0:
            print(f"Compared {index + 1}/{len(ids)} queries", flush=True)

    summaries = {}
    scores_by_width = {}
    for width in widths:
        scores = evaluate(top_by_width[width], gold)
        scores_by_width[width] = scores["per_query"]
        metrics = {}
        for key in ("ndcg_at_10", "recall_at_10", "hit_at_1"):
            metrics[key] = scores[key]
        metrics["hit_at_10"] = sum(score["recall_at_10"] > 0 for score in scores["per_query"].values()) / len(ids)
        timing = {}
        for field in ("bm25_ms", "dense_ms", "rrf_ms", "retrieval_ms"):
            timing[field] = np.percentile([row["widths"][width][field] for row in results], [50, 95]).tolist()
        summaries[width] = {"metrics": metrics, "timing_p50_p95_ms": timing}

    comparisons = {}
    samples = np.random.default_rng(20261110).integers(0, len(ids), size=(10000, len(ids)))
    for earlier, later in ((1, 2), (2, 3)):
        name = f"{earlier}_to_{later}"
        rows = [row["expansions"][name] for row in results]
        comparison = {}
        for key in rows[0]:
            comparison[key] = sum(row[key] for row in rows)
        comparison["queries_with_added_gold_in_top10"] = sum(row["added_gold_in_top10"] > 0 for row in rows)
        comparison["queries_gained_gold_in_top10"] = sum(row["gold_gained_in_top10"] > 0 for row in rows)
        comparison["queries_lost_gold_from_top10"] = sum(row["gold_lost_from_top10"] > 0 for row in rows)
        comparison["added_articles_p50_p95"] = np.percentile([row["added_articles"] for row in rows], [50, 95]).tolist()
        differences = np.array([
            scores_by_width[later][q]["ndcg_at_10"] - scores_by_width[earlier][q]["ndcg_at_10"] for q in ids
        ])
        comparison["ndcg_queries_improved"] = int(np.count_nonzero(differences > 0))
        comparison["ndcg_queries_worsened"] = int(np.count_nonzero(differences < 0))
        comparison["ndcg_delta"] = float(differences.mean())
        comparison["ndcg_delta_ci95"] = np.percentile(differences[samples].mean(axis=1), [2.5, 97.5]).tolist()
        comparisons[name] = comparison

    summary = {"query_count": len(ids), "verified_original_pre_rankings": len(ids),
               "widths": summaries, "comparisons": comparisons}
    write_json(RECORD / "pre-width-cost.json", {"summary": summary, "rows": results})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
