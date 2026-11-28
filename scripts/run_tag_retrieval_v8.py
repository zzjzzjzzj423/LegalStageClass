"""Evaluate the v7 retriever inside the shared BGE-M3 domain directory."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from math import isfinite
from pathlib import Path
from statistics import mean

from run_tag_retrieval_v4 import (
    DEFAULT_COMPARISON, POOL, ROOT, cached_dense, fuse, parse_weights, read_json, run_metrics,
)
from run_tag_retrieval_v7 import final_bert_tags, inputs, reference_map

from legal_stage_class.navigation import LocalBgeNavigator
from legal_stage_class.reference_bonus import BonusConfig
from legal_stage_class.retrieval import BM25
from legal_stage_class.util import write_json, write_jsonl


UPSTREAM_COMMIT = "553e2e9ea49f0433e950c519279ada8bc066220e"
MODEL_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
MODEL_DIR = ROOT / "models/bge-m3"
FILE_DOMAINS = ROOT / "data/processed/file_domains.jsonl"
SHARED_FINAL = ROOT / "configs/stard_final_308_v6.json"
TOP_DOMAINS = 4
MAX_FILES = 255
DEFAULT_WEIGHTS = (0.09, 0.60, 0.31)
DEFAULT_CONFIG = BonusConfig(curve="cap-1", neighbors=216, bonus=4, bonus_mode="frequency")


def label_config(neighbors, cap, bonus):
    return BonusConfig(f"cap-{cap:g}", neighbors, bonus, "frequency")


def parse_label_params(value):
    try:
        k, d, b = value.split(",")
        neighbors, cap, bonus = int(k), float(d), float(b)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("use K,D,B: neighbor count, direct cap, reference bonus") from exc
    if (neighbors < 0 or not isfinite(cap) or cap <= 0 or not isfinite(bonus) or bonus < 0
            or (neighbors == 0 and bonus != 0)):
        raise argparse.ArgumentTypeError("use K >= 0, D > 0 and B >= 0; use B = 0 if K = 0")
    return label_config(neighbors, cap, bonus)


def shared_directories(data, ids, questions):
    import torch

    if os.environ.get("LEGAL_STAGE_CLASS_NAVIGATION_QUERY_PREFIX"):
        raise ValueError("unset LEGAL_STAGE_CLASS_NAVIGATION_QUERY_PREFIX to match the shared 308-query run")
    torch.set_num_threads(4)
    navigator = LocalBgeNavigator(FILE_DOMAINS, str(MODEL_DIR), data["laws"])
    navigator.warm()
    all_articles = {row["article_id"] for row in data["corpus"]}
    routes, allowed = {}, {}
    for i, qid in enumerate(ids, 1):
        route = navigator.select_domains(questions[qid], TOP_DOMAINS, MAX_FILES)
        article_ids = {aid for law in route.pop("laws") for aid in law["article_ids"]}
        if not article_ids or not article_ids <= all_articles:
            raise ValueError(f"invalid article directory for query {qid}")
        allowed[qid] = article_ids
        routes[qid] = {"query_id": qid, **route, "allowed_article_count": len(article_ids)}
        if i == 1 or i % 25 == 0 or i == len(ids):
            print(f"[v8] Shared directories: {i}/{len(ids)}", flush=True)
    return routes, allowed


def directory_coverage(ids, allowed, routes, refs):
    overlap = {qid: len(allowed[qid] & refs[qid]) for qid in ids}
    return {
        "mean_file_count": mean(routes[qid]["file_count"] for qid in ids),
        "mean_article_count": mean(len(allowed[qid]) for qid in ids),
        "reference_article_retention": mean(overlap[qid] / len(refs[qid]) for qid in ids),
        "reference_pairs_retained": sum(overlap.values()),
        "reference_pairs_total": sum(len(refs[qid]) for qid in ids),
        "full_coverage_queries": sum(overlap[qid] == len(refs[qid]) for qid in ids),
        "zero_coverage_queries": sum(overlap[qid] == 0 for qid in ids),
    }


def evaluate_final(out, weights, config=DEFAULT_CONFIG):
    data, _, label_ranker, identity = inputs()
    ids = data["splits"]["final"]
    if ids != read_json(SHARED_FINAL)["query_ids"]:
        raise ValueError("the final split must match the shared 308-query experiment in both IDs and order")
    tags = final_bert_tags(ids, identity)
    questions = {row["query_id"]: row["text"] for row in data["queries"]}
    routes, allowed = shared_directories(data, ids, questions)
    out.mkdir(parents=True, exist_ok=False)
    write_jsonl(out / "domain_routes.jsonl", routes.values())

    print("[v8] Ranking BM25 and BERT labels inside each directory", flush=True)
    bm25_ranker = BM25(data["corpus"])
    bm25, labels = [], []
    for i, qid in enumerate(ids, 1):
        bm25.append(bm25_ranker.topk(questions[qid], POOL, allowed_ids=allowed[qid]))
        scores = label_ranker.prepare(tags[qid], [config.neighbors], curves=(config.curve,),
                                      bonus_modes=(config.bonus_mode,), allowed_ids=allowed[qid])
        labels.append(scores.topk(config, POOL))
        if i % 50 == 0 or i == len(ids):
            print(f"[v8] BM25 and BERT labels: {i}/{len(ids)}", flush=True)
    del bm25_ranker

    print("[v8] Ranking cached BGE-M3 vectors inside each directory", flush=True)
    dense, provenance = cached_dense(data, ids, DEFAULT_COMPARISON, allowed_by_query=allowed)
    rankings = fuse(bm25, dense, labels, weights=weights)
    for qid, *per_query_rankings in zip(ids, bm25, dense, labels, rankings, strict=True):
        if any(aid not in allowed[qid] for ranking in per_query_rankings for aid, _ in ranking):
            raise RuntimeError(f"a v8 route returned an article outside the directory for query {qid}")

    refs = reference_map(data, ids)
    result = {
        "version": "v8",
        "identity": identity,
        "config": asdict(config),
        "directory": {
            "upstream_commit": UPSTREAM_COMMIT,
            "navigation_model": "BAAI/bge-m3",
            "model_revision": MODEL_REVISION,
            "top_domains": TOP_DOMAINS,
            "max_files": MAX_FILES,
            **directory_coverage(ids, allowed, routes, refs),
        },
        "dense_source": provenance,
        "label_only": run_metrics(ids, labels, refs),
        "selected_fusion": {"weights": weights, **run_metrics(ids, rankings, refs)},
    }
    write_jsonl(out / "retrieval/rankings.jsonl", (
        {"query_id": qid, "ranking": [{"article_id": aid, "rank": i, "score": value}
                                      for i, (aid, value) in enumerate(ranking, 1)]}
        for qid, ranking in zip(ids, rankings, strict=True)
    ))
    write_json(out / "retrieval/metrics.json", result["selected_fusion"])
    write_json(out / "final_metrics.json", result)
    print(json.dumps({"directory": result["directory"], "selected_fusion": result["selected_fusion"]},
                     ensure_ascii=False, indent=2))
    print(f"[v8] Saved final metrics: {out / 'final_metrics.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tag-weights", type=parse_weights, default=DEFAULT_WEIGHTS,
                        help="BM25,Dense,Label RRF weights (default: 0.09,0.60,0.31)")
    parser.add_argument("--label-params", type=parse_label_params, default=DEFAULT_CONFIG,
                        help="K,D,B: neighbor count, direct cap and reference bonus (default: 216,1,4)")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output directory")
    if not (MODEL_DIR / "pytorch_model.bin").is_file():
        parser.error(f"missing BGE-M3 revision {MODEL_REVISION} in {MODEL_DIR}; see docs/concept-tagging.md")
    evaluate_final(args.output, args.tag_weights, args.label_params)


if __name__ == "__main__":
    main()
