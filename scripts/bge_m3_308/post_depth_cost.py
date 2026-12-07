"""Compare Jev candidate depths on the verified M3 shortlists."""

import json
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from candidate_coverage import CACHE, RECORD, RUNS, frozen_run, read_json
from data.processed.prepare_stard import load_dataset
from legal_stage_class import jev_budget
from legal_stage_class.jev_cache import JevDecisionCache, post_rerank_cache_identity
from legal_stage_class.metrics import evaluate
from legal_stage_class.providers import Jev, ProviderLedger
from legal_stage_class.util import read_jsonl, write_json


def main():
    load_dotenv(encoding="utf-8-sig")
    os.environ["TYPESAFE_JEV_MODEL"] = "jev-1.14.0"
    os.environ["TYPESAFE_JEV_URL"] = "https://api.typesafe.ai/v1/systemone"
    jev_budget.BUDGET_TOKENS = 20_000_000_000 // jev_budget.NANODOLLARS_PER_INPUT_TOKEN
    ids = read_json(Path("configs/stard_final_308_v6.json"))["query_ids"]
    build = read_json(RECORD / "corpus-build.json")
    dataset = load_dataset(Path("data/processed/stard") / build["dataset_hash"])
    archived = frozen_run("jev_post_rerank", ids, build)
    offline = read_json(RECORD / "candidate-coverage.json")["post_rows"]
    original_ledger = read_jsonl(RUNS / "bge-m3-v6-final-jev_post_rerank/provider_ledger.jsonl")
    original_cost = {}
    for entry in original_ledger:
        if entry["operation"] == "jev_post_choice":
            original_cost[entry["query_id"]] = entry
    assert set(original_cost) == set(ids)

    articles = {}
    for article in dataset["corpus"]:
        articles[article["article_id"]] = article
    gold = defaultdict(set)
    for row in dataset["qrels"]:
        if row["relevance"] > 0:
            gold[row["query_id"]].add(row["article_id"])
    cache = JevDecisionCache(CACHE)
    destination = RECORD / "post-depth-requests"
    destination.mkdir(exist_ok=True)

    def rerank(job):
        depth, query, text, shortlist = job
        path = destination / f"{depth}-{query}.json"
        if path.is_file():
            row = read_json(path)
            assert row["shortlist"] == shortlist
            return row
        candidates = [articles[article_id] for article_id in shortlist]
        cache_key, identity = post_rerank_cache_identity(text, candidates)
        ledger = ProviderLedger()
        ranking, metadata = Jev(
            ledger, run_id=f"bge-m3-v6-post-depth-{depth}", query_id=query,
        ).rerank(text, candidates)
        assert len(ledger.entries) == 1
        row = {"query_id": query, "depth": depth, "shortlist": shortlist,
               "ranking": [article for article, _ in ranking[:10]], "request": ledger.entries[0]}
        write_json(path, row)
        cache.store_post_rerank(cache_key, identity, ranking, metadata)
        return row

    jobs = []
    rows_by_depth = defaultdict(list)
    for original, extension in zip(archived, offline, strict=True):
        q = original["query_id"]
        shortlist = extension["shortlist_article_ids"]
        assert q == extension["query_id"] and shortlist[:30] == original["shortlist_article_ids"]
        rows_by_depth[30].append({
            "query_id": q, "ranking": [rank["article_id"] for rank in original["ranking"]],
            "request": original_cost[q],
        })
        for depth in (20, 40, 50):
            jobs.append((depth, q, original["query"], shortlist[:depth]))

    for job in jobs[:2]:
        row = rerank(job)
        rows_by_depth[row["depth"]].append(row)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(2, len(jobs), 4):
            for row in pool.map(rerank, jobs[start:start + 4]):
                rows_by_depth[row["depth"]].append(row)

    summary = {}
    for depth in (20, 30, 40, 50):
        rows = rows_by_depth[depth]
        assert [row["query_id"] for row in rows] == ids
        rankings = {}
        for row in rows:
            rankings[row["query_id"]] = row["ranking"]
        metrics = evaluate(rankings, gold)
        metrics["hit_at_10"] = sum(item["recall_at_10"] > 0 for item in metrics["per_query"].values()) / len(ids)
        tokens = sum(row["request"]["usage"]["input_tokens"] for row in rows)
        p50, p95 = np.percentile([row["request"]["elapsed_ms"] for row in rows], [50, 95]).tolist()
        metrics.update(input_tokens=tokens, estimated_usd=jev_budget.cost_usd(tokens),
                       request_p50_ms=p50, request_p95_ms=p95)
        summary[depth] = metrics
    write_json(RECORD / "post-depth-cost.json", summary)
    for depth, metrics in summary.items():
        print(depth, {key: value for key, value in metrics.items() if key != "per_query"})


if __name__ == "__main__":
    main()
