"""Compare three-way RRF weights using frozen final rankings and cached vectors."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from run_tag_retrieval_v4 import DEFAULT_COMPARISON, ROOT, cached_dense, fuse, read_json, run_metrics
from legal_stage_class.data import load_dataset
from legal_stage_class.util import read_jsonl, write_json


def candidate_ranks(routes, constant=60, k=10):
    # Outside these prefixes, a document cannot beat the k documents supplied
    # by the route that has at least one third of the total weight.
    limit = 3 * (constant + k) - constant if all(len(ranking) >= k for ranking in routes) else max(map(len, routes))
    ids = sorted({aid for ranking in routes for aid, _ in ranking[:limit]})
    mapping = {aid: j for j, aid in enumerate(ids)}
    denominators = np.full((3, len(ids)), np.inf, dtype=np.float64)
    for route, ranking in enumerate(routes):
        for r, (aid, _) in enumerate(ranking, 1):
            if aid in mapping:
                denominators[route, mapping[aid]] = constant + r
    return ids, denominators


def evaluate_grid(ids, routes, refs, weights):
    hits = np.zeros((len(ids), len(weights), 2), dtype=bool)
    recall = np.zeros(hits.shape[:2], dtype=np.float32)
    ndcg = np.zeros_like(recall)
    discount = 1. / np.log2(np.arange(2, 12))
    for qi, (qid, r1, r2, r3) in enumerate(zip(ids, *routes, strict=True)):
        articles, ranks = candidate_ranks((r1, r2, r3))
        relevance = np.array([aid in refs[qid] for aid in articles])
        scores = weights[:, 0, None] / ranks[0] + weights[:, 1, None] / ranks[1] + weights[:, 2, None] / ranks[2]
        # Stable sort preserves the project's article-ID tie-break, including
        # ties at the boundary of the top ten.
        top = np.argsort(-scores, axis=1, kind="stable")[:, :10]
        matched = relevance[top]
        hits[qi, :, 0] = matched[:, 0]
        hits[qi, :, 1] = matched.any(axis=1)
        recall[qi] = matched.sum(axis=1) / len(refs[qid])
        ndcg[qi] = np.sum(matched * discount, axis=1) / discount[:min(10, len(refs[qid]))].sum()
    return hits, recall, ndcg


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--comparison", type=Path, default=DEFAULT_COMPARISON)
    args = p.parse_args()
    src = read_json(args.comparison / "dense_sources.json")
    data = load_dataset(ROOT / "data/processed/stard" / src["dataset_hash"])
    ids = data["splits"]["final"]
    refs = {qid:set() for qid in ids}
    for row in data["qrels"]:
        if row["query_id"] in refs and row["relevance"] > 0:
            refs[row["query_id"]].add(row["article_id"])
    dense, _ = cached_dense(data, ids, args.comparison)
    bm25 = {row["query_id"]:row["ranking"] for row in read_jsonl(args.comparison/"common_bm25_rankings.jsonl")}
    label = {row["query_id"]:row["ranking"] for row in read_jsonl(args.run/"final_label_rankings.jsonl")}
    routes = ([bm25[qid] for qid in ids], dense, [label[qid] for qid in ids])
    integer_weights = np.array([(a,100-a-c,c) for a in range(101) for c in range(101-a)])
    weights = integer_weights / 100.
    print(f"[fusion] comparing {len(weights)} weights on {len(ids)} final queries", flush=True)
    hits, recall, ndcg = evaluate_grid(ids, routes, refs, weights)
    h1, h10 = hits.sum(axis=0).T
    r, n = recall.mean(axis=0), ndcg.mean(axis=0)
    current = read_json(args.run/"final_metrics.json")
    old_sweep = read_json(args.comparison/"v3/rrf-weight-sweep/results_fine.json")
    old1 = old_sweep["winners"]["any_weight"]["hit_at_1"]["hit_at_1_count"]
    old10 = max(row["hit_at_10_count"] for row in old_sweep["grid_results"])
    for row in current["fusion_comparisons"]:
        j = np.flatnonzero((integer_weights == np.rint(np.array(row["weights"])*100)).all(axis=1)).item()
        assert (h1[j],h10[j]) == (row["v4"]["hit_at_1_count"],row["v4"]["hit_at_10_count"])

    def pick(mask, objective):
        valid = np.flatnonzero(mask)
        return max(valid, key=objective) if len(valid) else None

    def row(j):
        return {"weights":weights[j].tolist(), "hit_at_1_count":int(h1[j]), "hit_at_10_count":int(h10[j]),
                "hit_at_1":float(h1[j]/len(ids)), "hit_at_10":float(h10[j]/len(ids)),
                "recall_at_10":float(r[j]), "ndcg_at_10":float(n[j])}

    all_rows = np.ones(len(weights),dtype=bool)
    both = (h1>old1)&(h10>old10)&(integer_weights>0).all(axis=1)
    both_equal = (h1>=old1)&(h10>old10)&(integer_weights>0).all(axis=1)
    objectives = {
        "highest_tag_strictly_beating_both_v3_records": pick(both, lambda j:(integer_weights[j,2],h10[j],h1[j],n[j])),
        "highest_tag_matching_v3_top1_and_beating_v3_top10":pick(both_equal,lambda j:(integer_weights[j,2],h10[j],h1[j],n[j])),
        "balanced_at_least_20_percent_tag":pick(integer_weights[:,2]>=20,lambda j:(h1[j]+h10[j],min(h1[j]-old1,h10[j]-old10),n[j])),
        "balanced_at_least_30_percent_tag":pick(integer_weights[:,2]>=30,lambda j:(h1[j]+h10[j],min(h1[j]-old1,h10[j]-old10),n[j])),
        "best_hit_at_1":pick(all_rows,lambda j:(h1[j],h10[j],n[j])),
        "best_hit_at_10":pick(all_rows,lambda j:(h10[j],h1[j],n[j])),
    }
    profile = {str(i):row(pick(integer_weights[:,2]==i,lambda j:(h1[j],h10[j],n[j]))) for i in range(101)}
    checks = {}
    for name,j in objectives.items():
        if j is not None:
            exact = run_metrics(ids,fuse(*routes,weights=weights[j]),refs)
            assert (h1[j],h10[j]) == (exact["hit_at_1_count"],exact["hit_at_10_count"])
            checks[name] = {"weights":weights[j].tolist(),**exact}
    # A within-final check estimates weight-selection stability; it does not
    # turn this previously explored split into an independent test set.
    order = list(range(len(ids)))
    random.Random(42).shuffle(order)
    folds = np.array_split(order,5)
    fold_choices, fold_hits = [], []
    feasible = np.flatnonzero((integer_weights[:,2]>=20)&(integer_weights>0).all(axis=1))
    for fold in folds:
        take = np.ones(len(ids),dtype=bool)
        take[fold]=False
        train1,train10=hits[take].sum(axis=0).T
        train_ndcg = ndcg[take].mean(axis=0)
        j=max(feasible,key=lambda x:(train1[x]+train10[x],train1[x],train_ndcg[x]))
        fold_choices.append(weights[j].tolist())
        fold_hits.append(hits[fold,j].sum(axis=0))
    cross = np.sum(fold_hits,axis=0).tolist()
    result = {"query_count":len(ids),"grid_size":len(weights),"old_best_hit_at_1_count":old1,"old_best_hit_at_10_count":old10,
              "choices":checks,"top1_profile_by_label_percentage":profile,
              "within_final_five_fold":{"weights":fold_choices,"hits":cross},
              "grid":[row(j) for j in range(len(weights))]}
    write_json(args.run/"fusion_sweep.json",result)
    print(json.dumps({k:v for k,v in result.items() if k not in ("grid","top1_profile_by_label_percentage")},ensure_ascii=False),flush=True)


if __name__ == "__main__":
    main()
