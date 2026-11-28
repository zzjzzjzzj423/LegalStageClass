"""Sweep v8 label and fusion parameters while holding the shared directory fixed."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from itertools import product
from pathlib import Path

import numpy as np

from run_tag_retrieval_v4 import DEFAULT_COMPARISON, POOL, cached_dense, fuse, read_json, run_metrics
from run_tag_retrieval_v7 import DEFAULT_WEIGHTS, FINAL_CONFIG, final_bert_tags, inputs, reference_map
from run_tag_retrieval_v8 import MAX_FILES, MODEL_REVISION, SHARED_FINAL, TOP_DOMAINS, UPSTREAM_COMMIT, label_config
from sweep_label_fusion import evaluate_grid

from legal_stage_class.reference_bonus import BonusConfig
from legal_stage_class.retrieval import BM25
from legal_stage_class.util import digest, read_jsonl, write_json, write_jsonl


NEIGHBORS = (8, 16, 24, 32, 40, 55, 64, 75, 96, 128, 160)
CAPS = (1, 1.5, 2, 3, 4)
BONUSES = (.5, 1, 1.5, 2, 3, 4, 6, 8, 12)
COARSE_WEIGHTS = (
    DEFAULT_WEIGHTS, (.22, .44, .34), (.10, .60, .30), (.10, .70, .20), (.10, .80, .10),
    (.20, .60, .20), (.24, .52, .24), (.16, .44, .40), (.16, .36, .48), (.06, .56, .38),
)
PREFIX = 150  # With three routes and RRF k=60, outside the first 150 cannot beat ten entries on the heaviest route.
DISCOUNT = 1 / np.log2(np.arange(2, 12))


def shared_run_inputs(run, data, identity):
    report = read_json(run / "final_metrics.json")
    ids = data["splits"]["final"]
    expected = {"upstream_commit": UPSTREAM_COMMIT, "model_revision": MODEL_REVISION,
                "top_domains": TOP_DOMAINS, "max_files": MAX_FILES}
    if (report.get("version") != "v8" or report["identity"] != identity
            or ids != read_json(SHARED_FINAL)["query_ids"]
            or any(report["directory"].get(key) != value for key, value in expected.items())):
        raise ValueError("directory run must use the same 308 queries, model and v8 routing")
    laws = {row["law_id"]: set(row["article_ids"]) for row in data["laws"]}
    rows = read_jsonl(run / "domain_routes.jsonl")
    if [row["query_id"] for row in rows] != ids:
        raise ValueError("directory route IDs do not match final")
    allowed = {}
    for row in rows:
        files = set(row["candidate_law_ids"])
        articles = set().union(*(laws[law_id] for law_id in files))
        if (len(files) != row["file_count"] or not 0 < len(files) <= MAX_FILES
                or len(articles) != row["allowed_article_count"] or not articles):
            raise ValueError(f"invalid saved directory for query {row['query_id']}")
        allowed[row["query_id"]] = articles
    return ids, allowed, report, digest(rows)


def fixed_routes(run, out, data, identity):
    ids, allowed, report, directory_id = shared_run_inputs(run, data, identity)
    identity_file, rank_file = out / "fixed_routes.json", out / "fixed_routes.jsonl"
    route_identity = {"dataset": identity["dataset_hash"], "directory": directory_id,
                      "dense_source": report["dense_source"], "depth": POOL}
    if identity_file.is_file():
        if read_json(identity_file) != route_identity:
            raise ValueError("saved ranking inputs belong to a different v8 run")
        rows = read_jsonl(rank_file)
        if [row["query_id"] for row in rows] != ids:
            raise ValueError("saved ranking IDs do not match final")
        return ids, allowed, report, [row["bm25"] for row in rows], [row["dense"] for row in rows]
    out.mkdir(parents=True, exist_ok=True)
    print("[v8-tune] Ranking the fixed BM25 and Dense routes once", flush=True)
    questions = {row["query_id"]: row["text"] for row in data["queries"]}
    bm = BM25(data["corpus"])
    bm25 = [bm.topk(questions[qid], POOL, allowed_ids=allowed[qid]) for qid in ids]
    del bm
    dense, provenance = cached_dense(data, ids, DEFAULT_COMPARISON, allowed_by_query=allowed)
    if provenance != route_identity["dense_source"]:
        raise ValueError("Dense cache does not match the original v8 run")
    write_jsonl(rank_file, ({"query_id": qid, "bm25": b, "dense": d}
                           for qid, b, d in zip(ids, bm25, dense, strict=True)))
    write_json(identity_file, route_identity)
    return ids, allowed, report, bm25, dense


def joint_grid(configs, weights, ids, allowed, tags, ranker, bm25, dense, refs):
    """Exact Top 10 using prefixes to enumerate candidates and full ranks to score them."""
    curves = sorted({config.curve for config in configs})
    limits = sorted({config.neighbors for config in configs if config.neighbors})
    curve_index = [curves.index(config.curve) for config in configs]
    scales = np.array([config.bonus for config in configs])[:, None]
    hits = np.empty((len(ids), len(configs), len(weights), 2), dtype=bool)
    recall = np.empty(hits.shape[:-1], dtype=np.float64)
    ndcg = np.empty_like(recall)
    for i, (qid, bm, de) in enumerate(zip(ids, bm25, dense, strict=True)):
        # A prefix covers the exact Top 10: each excluded article is below the
        # tenth-place lower bound supplied by a sufficiently long base route.
        guarantee = min(max(w[0] if len(bm) >= 10 else 0, w[1] if len(de) >= 10 else 0) for w in weights)
        prefix = min(POOL, max(PREFIX, int(np.ceil(70 / guarantee)) - 60)) if guarantee else POOL
        outer = tuple(sorted({aid for aid, _ in bm[:prefix]} | {aid for aid, _ in de[:prefix]}))
        scores = ranker.prepare(tags[qid], limits, curves=tuple(curves), bonus_modes=("frequency",),
                                extra_candidates=outer, allowed_ids=allowed[qid])
        ids_by_column = scores.article_ids
        columns = {aid: j for j, aid in enumerate(ids_by_column)}
        outside = np.array([columns[aid] for aid in outer], dtype=np.intp)
        is_outer = np.zeros(len(columns), dtype=bool)
        is_outer[outside] = True
        direct = np.stack([scores.direct_score(curve) for curve in curves])[curve_index]
        bonus = np.stack([scores.bonuses[c.neighbors, "frequency"] if c.neighbors
                          else np.zeros_like(scores.overlaps) for c in configs])
        combined = direct + scales * bonus
        label_order = np.argsort(-combined, axis=1, kind="stable")
        label_prefix = label_order[:, :prefix]
        positions = np.arange(1, len(columns) + 1, dtype=np.int32)[None, :]
        inverse = np.empty_like(label_order, dtype=np.int32)
        np.put_along_axis(inverse, label_order, positions, axis=1)
        outer_label_den = np.where((combined[:, outside] > 0) & (inverse[:, outside] <= POOL),
                                   60 + inverse[:, outside], np.inf)
        label_mask = (np.take_along_axis(combined, label_prefix, axis=1) > 0) & ~is_outer[label_prefix]
        label_den = 60 + positions[:, :label_prefix.shape[1]]
        candidates = np.concatenate((np.broadcast_to(outside, (len(configs), len(outside))), label_prefix), axis=1)
        truth = np.array([aid in refs[qid] for aid in ids_by_column])
        bm_ranks = {aid: 60 + j for j, (aid, _) in enumerate(bm, 1)}
        dense_ranks = {aid: 60 + j for j, (aid, _) in enumerate(de, 1)}
        bm_den = np.array([bm_ranks.get(aid, np.inf) for aid in ids_by_column])
        dense_den = np.array([dense_ranks.get(aid, np.inf) for aid in ids_by_column])
        for j, w in enumerate(weights):
            base = w[0] / bm_den + w[1] / dense_den
            outer_rrf = base[outside] + w[2] / outer_label_den
            label_rrf = np.where(label_mask, base[label_prefix] + w[2] / label_den, -np.inf)
            rrf = np.concatenate((outer_rrf, label_rrf), axis=1)
            order = np.lexsort((candidates, -rrf), axis=1)[:, :10]
            top = truth[np.take_along_axis(candidates, order, axis=1)]
            hits[i, :, j, 0] = top[:, 0]
            hits[i, :, j, 1] = top.any(axis=1)
            recall[i, :, j] = top.sum(axis=1) / len(refs[qid])
            ndcg[i, :, j] = np.sum(top * DISCOUNT, axis=1) / DISCOUNT[:min(10, len(refs[qid]))].sum()
        if (i + 1) % 50 == 0 or i + 1 == len(ids):
            print(f"[v8-tune] Joint grid: {i + 1}/{len(ids)} queries", flush=True)
    return hits.reshape(len(ids), -1, 2), recall.reshape(len(ids), -1), ndcg.reshape(len(ids), -1)


def dense_weight_grid():
    return tuple((b / 100, d / 100, (100 - b - d) / 100)
                 for b in range(4, 43, 2) for d in range(30, 89, 2)
                 if 4 <= 100 - b - d <= 50) + ((0., 1., 0.), (.16, .84, 0.), (.30, .70, 0.))


def attach_stats(settings, hits, recall, ndcg):
    h1, h10 = hits.sum(axis=0).T.tolist()
    return [
        {"config": asdict(config), "weights": weights,
         "hit_at_1_count": a, "hit_at_10_count": b,
         "hit_at_1": a / len(hits), "hit_at_10": b / len(hits),
         "recall_at_10": r, "ndcg_at_10": n}
        for (config, weights), a, b, r, n in zip(
            settings, h1, h10, recall.mean(axis=0).tolist(), ndcg.mean(axis=0).tolist(), strict=True)
    ]


def head_tail(record):
    return record["hit_at_1_count"], record["hit_at_10_count"]


def balanced(record, baseline):
    a, b = head_tail(record)
    return (min(a - baseline[0], b - baseline[1]), a + b, record["ndcg_at_10"],
            -record["config"]["neighbors"], record["weights"][2])


def crossfold(settings, hits, ndcg, folds=5):
    # Pick each fold's settings using only the other folds, and only the
    # declared grid. The later adaptive search is excluded.
    groups = np.array_split(np.random.default_rng(42).permutation(len(hits)), folds)
    reports = []
    for group in groups:
        use = np.ones(len(hits), dtype=bool)
        use[group] = False
        counts = hits[use].sum(axis=0)
        base = counts[0]
        margins = np.min(counts - base, axis=1)
        quality = ndcg[use].mean(axis=0)
        chosen = np.lexsort((np.arange(len(settings)), -quality, -counts.sum(axis=1), -margins))[0]
        config, weights = settings[chosen]
        reports.append({"query_count": len(group), "config": asdict(config), "weights": weights,
                        "baseline_hits": hits[group, 0].sum(axis=0).tolist(),
                        "tuned_hits": hits[group, chosen].sum(axis=0).tolist()})
    return {"seed": 42, "folds": reports,
            "baseline_hits": np.sum([x["baseline_hits"] for x in reports], axis=0).tolist(),
            "tuned_hits": np.sum([x["tuned_hits"] for x in reports], axis=0).tolist()}


def save_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        output = csv.writer(handle)
        output.writerow(("neighbors", "direct_cap", "reference_bonus", "bm25_weight", "dense_weight",
                         "label_weight", "hit_at_1_count", "hit_at_10_count", "hit_at_1", "hit_at_10",
                         "recall_at_10", "ndcg_at_10"))
        for row in rows:
            c = row["config"]
            output.writerow((c["neighbors"], c["curve"].removeprefix("cap-"), c["bonus"],
                             *row["weights"], *head_tail(row), row["hit_at_1"], row["hit_at_10"],
                             row["recall_at_10"], row["ndcg_at_10"]))


def refine(out, ids, allowed, tags, ranker, bm25, dense, refs):
    previous = read_json(out / "sweep.json")
    baseline = head_tail(previous["baseline"])
    weights = (
        DEFAULT_WEIGHTS, (.10, .60, .30), (.12, .56, .32), (.14, .54, .32),
        (.12, .54, .34), (.10, .56, .34), (.14, .56, .30), (.14, .58, .28),
    )
    neighbors = (48, 56, 64, 68, 72, 75, 80, 88, 96, 104, 112, 120, 124, 128, 132, 136,
                 144, 152, 160, 168, 176, 184, 192, 208, 224)
    configs = list(dict.fromkeys([FINAL_CONFIG, *(label_config(k, d, b) for k, d, b in product(
        neighbors, (1, 1.25, 1.5), (.5, 2, 4, 8, 10, 12, 14, 16, 20, 24)))]))
    settings = list(product(configs, weights))
    print(f"[v8-tune] Focused refinement: {len(settings)} combinations", flush=True)
    rows = attach_stats(settings, *joint_grid(configs, weights, ids, allowed, tags, ranker, bm25, dense, refs))
    if head_tail(rows[0]) != baseline:
        raise ValueError("refinement does not reproduce the original v8 baseline")
    rows.sort(key=lambda r: balanced(r, baseline), reverse=True)
    key = lambda row: balanced(row, baseline)
    old = previous["champions"]
    result = {
        "best_balanced": max(rows[0], old["best_balanced"], key=key),
        "best_at_most_75_neighbors": max(
            next(r for r in rows if r["config"]["neighbors"] <= 75), old["best_at_most_75_neighbors"], key=key),
        "best_with_tag_weight_at_least_30pct": max(
            next(r for r in rows if r["weights"][2] >= .30), old["best_with_tag_weight_at_least_30pct"], key=key),
        "best_hit_at_10": max([*rows, old["best_hit_at_10"]],
                             key=lambda r: (*head_tail(r)[::-1], r["ndcg_at_10"])),
    }
    for name, winner in result.items():
        cfg = BonusConfig(**winner["config"])
        labels = [ranker.prepare(tags[qid], [cfg.neighbors], curves=(cfg.curve,),
                                 bonus_modes=(cfg.bonus_mode,), allowed_ids=allowed[qid]).topk(cfg, POOL)
                  for qid in ids]
        ranking = fuse(bm25, dense, labels, weights=winner["weights"])
        check = run_metrics(ids, ranking, refs)
        if head_tail(check) != head_tail(winner) or abs(check["ndcg_at_10"] - winner["ndcg_at_10"]) > 1e-10:
            raise ValueError(f"refinement differs from regular retrieval for {name}")
        winner.update(check)
        if name == "best_balanced":
            write_jsonl(out / "refined_best_rankings.jsonl", (
                {"query_id": qid, "ranking": row} for qid, row in zip(ids, ranking, strict=True)))
    save_csv(out / "refined_settings.csv", rows)
    summary = {"settings_count": len(rows), "champions": result,
               "note": "Adaptive refinement on the same final queries, excluded from crossfold validation."}
    write_json(out / "refinement.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--refine", action="store_true", help="refine a completed sweep without replacing its results")
    args = parser.parse_args()
    if args.refine and (not (args.output / "sweep.json").is_file() or (args.output / "refinement.json").exists()):
        parser.error("--refine needs a completed sweep and no existing refinement")
    if not args.refine and (args.output / "sweep.json").exists():
        parser.error("choose a new sweep output directory")
    data, _, ranker, identity = inputs()
    ids, allowed, original, bm25, dense = fixed_routes(args.directory_run, args.output, data, identity)
    tags, refs = final_bert_tags(ids, identity), reference_map(data, ids)
    if args.refine:
        refine(args.output, ids, allowed, tags, ranker, bm25, dense, refs)
        return
    configs = list(dict.fromkeys([FINAL_CONFIG, *(label_config(k, d, b) for k, d, b in
                                 product(NEIGHBORS, CAPS, BONUSES)),
                                 *(label_config(0, cap, 0) for cap in CAPS)]))
    settings = list(product(configs, COARSE_WEIGHTS))
    weights = dense_weight_grid()
    print(f"[v8-tune] Joint sweep: {len(settings)} combinations", flush=True)
    hits, recall, ndcg = joint_grid(configs, COARSE_WEIGHTS, ids, allowed, tags, ranker, bm25, dense, refs)
    coarse = attach_stats(settings, hits, recall, ndcg)
    original_metrics = original["selected_fusion"]
    baseline = head_tail(original_metrics)
    if (original["config"] != asdict(FINAL_CONFIG) or tuple(original_metrics["weights"]) != DEFAULT_WEIGHTS
            or head_tail(coarse[0]) != baseline
            or abs(coarse[0]["ndcg_at_10"] - original_metrics["ndcg_at_10"]) > 1e-10
            or abs(coarse[0]["recall_at_10"] - original_metrics["recall_at_10"]) > 1e-10):
        raise ValueError("joint grid does not reproduce the original v8 baseline")

    labels_cache = {}

    def label_rankings(config):
        if config not in labels_cache:
            labels_cache[config] = [ranker.prepare(
                tags[qid], [config.neighbors], pool=POOL, curves=(config.curve,),
                bonus_modes=(config.bonus_mode,), allowed_ids=allowed[qid],
            ).topk(config, POOL) for qid in ids]
        return labels_cache[config]

    weight_only = tuple(w for w in weights if w not in COARSE_WEIGHTS)
    wh, wr, wn = evaluate_grid(ids, (bm25, dense, label_rankings(FINAL_CONFIG)), refs, np.array(weight_only))
    weight_settings = list(product([FINAL_CONFIG], weight_only))
    rows = coarse + attach_stats(weight_settings, wh, wr, wn)
    folds = crossfold(settings + weight_settings, np.concatenate((hits, wh), axis=1),
                      np.concatenate((ndcg, wn), axis=1))
    by_score = sorted(coarse, key=lambda r: balanced(r, baseline), reverse=True)
    seeds = list(dict.fromkeys(BonusConfig(**r["config"]) for r in [
        *by_score[:4],
        max(coarse, key=lambda r: head_tail(r)),
        max(coarse, key=lambda r: head_tail(r)[::-1]),
        next(r for r in by_score if r["weights"][2] >= .30),
        next(r for r in by_score if 0 < r["config"]["neighbors"] <= 40),
        next(r for r in by_score if 0 < r["config"]["neighbors"] <= 75),
    ]))
    for i, config in enumerate((c for c in seeds if c != FINAL_CONFIG), 1):
        print(f"[v8-tune] Fusion sweep for seed {i}: {config}", flush=True)
        h, r, n = evaluate_grid(ids, (bm25, dense, label_rankings(config)), refs, np.array(weight_only))
        rows += attach_stats(list(product([config], weight_only)), h, r, n)

    key = lambda row: balanced(row, baseline)
    candidates = [r for r in rows if min(r["weights"]) > 0 and r["config"]["neighbors"] > 0]
    best = max(candidates, key=key)
    champions = {
        "best_balanced": best,
        "best_with_tag_weight_at_least_30pct": max((r for r in candidates if r["weights"][2] >= .30), key=key),
        "best_at_most_75_neighbors": max((r for r in candidates if r["config"]["neighbors"] <= 75), key=key),
        "best_fixed_fusion": max((r for r in candidates if r["weights"] == DEFAULT_WEIGHTS), key=key),
        "best_weights_only": max((r for r in candidates if r["config"] == asdict(FINAL_CONFIG)), key=key),
        "best_hit_at_1": max(candidates, key=lambda r: (*head_tail(r), r["ndcg_at_10"])),
        "best_hit_at_10": max(candidates, key=lambda r: (*head_tail(r)[::-1], r["ndcg_at_10"])),
        "dense_only": next(r for r in rows if r["weights"] == (0., 1., 0.)),
    }
    for name, champion in champions.items():
        ranking = fuse(bm25, dense, label_rankings(BonusConfig(**champion["config"])), weights=champion["weights"])
        check = run_metrics(ids, ranking, refs)
        if head_tail(check) != head_tail(champion) or abs(check["ndcg_at_10"] - champion["ndcg_at_10"]) > 1e-6:
            raise ValueError(f"fast sweep differs from regular retrieval for {name}")
        champion.update(check)
        if name == "best_balanced":
            write_jsonl(args.output / "best_rankings.jsonl", (
                {"query_id": qid, "ranking": row} for qid, row in zip(ids, ranking, strict=True)))
    summary = {
        "query_count": len(ids), "directory": original["directory"],
        "baseline": coarse[0], "settings_count": len(rows), "coarse_settings_count": len(settings),
        "weight_only_settings_count": len(weight_only),
        "strictly_better_count": sum(all(a > b for a, b in zip(head_tail(r), baseline)) for r in candidates),
        "champions": champions, "within_final_five_fold": folds,
        "note": "Exploratory tuning on final; crossfold uses only the predefined settings and held-out portions of final.",
    }
    save_csv(args.output / "all_settings.csv", sorted(rows, key=key, reverse=True))
    write_json(args.output / "sweep.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
