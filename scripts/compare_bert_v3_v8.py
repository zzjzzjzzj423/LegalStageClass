"""Compare 40 v3 and 160 v8 settings with identical weight ablations and domains.

Uses existing BERT predictions and cached BM25/Dense rankings only. It never
trains a model, changes production defaults, or calls an embedding API.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from datetime import datetime
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np

from run_tag_retrieval_v4 import POOL, read_json
from run_tag_retrieval_v7 import final_bert_tags, inputs, reference_map
from tune_tag_retrieval_v8 import fixed_routes
from legal_stage_class.metrics import score_query
from legal_stage_class.reference_bonus import BonusConfig
from legal_stage_class.retrieval import tag_overlap_topk, weighted_rrf
from legal_stage_class.util import read_jsonl, write_json

RUNS = ROOT / "artifacts/query-tagging"
DIRECTORY_RUN = RUNS / "eval-v8-20261111-175602-748422"
CACHE = RUNS / "v8-hyperparameter-sweep"
V3_CAPS = (1, 2, 3, 4, None)
SHARED_WEIGHTS_PERCENT = (
    (13,87,0), (12,78,10), (10,70,20), (10,65,25),
    (9,61,30), (9,60,31), (8,57,35), (8,52,40),
)
assert all(sum(w)==100 and all(isinstance(x,int) and x>=0 for x in w) for w in SHARED_WEIGHTS_PERCENT)
LABEL_WEIGHTS = tuple(w[2]/100 for w in SHARED_WEIGHTS_PERCENT)
SHARED_WEIGHTS = tuple(tuple(x/100 for x in w) for w in SHARED_WEIGHTS_PERCENT)
V8_WEIGHTS = SHARED_WEIGHTS
NEIGHBORS = (24, 75, 100, 150, 216)
DIRECT_CAPS = (1, 2)
REFERENCE_BONUSES = (2, 4)
DEFAULT_WEIGHTS = (.09, .60, .31)


def configs():
    v3weights = SHARED_WEIGHTS
    rows = []
    for cap,w in product(V3_CAPS,v3weights):
        rows.append({"experiment_id":f"v3-{len(rows)+1:03d}","version":"v3+domain",
                     "neighbors":0,"direct_cap":cap,"reference_bonus":0,
                     "bm25_weight":w[0],"dense_weight":w[1],"label_weight":w[2]})
    for j,(k,d,b,w) in enumerate(product(NEIGHBORS,DIRECT_CAPS,REFERENCE_BONUSES,V8_WEIGHTS),1):
        rows.append({"experiment_id":f"v8-{j:03d}","version":"v8",
                     "neighbors":k,"direct_cap":d,"reference_bonus":b,
                     "bm25_weight":w[0],"dense_weight":w[1],"label_weight":w[2]})
    assert len(rows)==200 and Counter(r["version"] for r in rows)=={"v3+domain":40,"v8":160}
    assert len({tuple(r.values()) for r in rows})==200
    assert all(math.isclose(sum(weight(r)),1) for r in rows)
    return rows


def weight(row):
    return tuple(row[k] for k in ("bm25_weight","dense_weight","label_weight"))


def csv_write(path, rows):
    rows = list(rows)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            record = row.copy()
            if "direct_cap" in record and record["direct_cap"] is None:
                record["direct_cap"] = "uncapped"
            writer.writerow(record)


def exact_fusion(bm25, dense, labels, weights):
    """Fuse full routes and resolve tied scores by article ID."""
    routes = (bm25, dense, labels)
    article_ids = sorted({article_id for route in routes for article_id, _ in route})
    positions = {}
    for position, article_id in enumerate(article_ids):
        positions[article_id] = position

    denominators = np.full((3, len(article_ids)), np.inf, dtype=np.float64)
    for route_index, route in enumerate(routes):
        for rank, (article_id, _) in enumerate(route, 1):
            denominators[route_index, positions[article_id]] = 60 + rank

    rankings = []
    for sparse_weight, dense_weight, label_weight in weights:
        scores = (sparse_weight / denominators[0] + dense_weight / denominators[1]
                  + label_weight / denominators[2])
        top = np.argsort(-scores, kind="stable")[:10]
        rankings.append([(article_ids[i], float(scores[i])) for i in top])
    return rankings


def metric(ranking, relevant):
    articles = [article_id for article_id, _ in ranking]
    scores = score_query(articles, relevant)
    return (
        scores["hit_at_1"],
        scores["hit_at_10"],
        scores["recall_at_10"],
        scores["ndcg_at_10"],
    )


def ranked(rows):
    return sorted(rows,key=lambda r:(-r["hit_at_10_count"],-r["hit_at_1_count"],-r["ndcg_at_10"],r["experiment_id"]))


def evaluate(out):
    out.mkdir(parents=True,exist_ok=False)
    plan=configs()
    write_json(out/"experiment_plan.json",{
        "definition":"Fixed before evaluation; no adaptive expansion or replacement of the 200 settings.",
        "selection_order":["hit_at_10_count descending","hit_at_1_count descending","ndcg_at_10 descending","experiment_id ascending"],
        "v3_caps":[1,2,3,4,"uncapped"],
        "shared_weight_ablation":{"tag_weights":LABEL_WEIGHTS,"weights_percent":SHARED_WEIGHTS_PERCENT,
                                  "rounded_to_integer_percentage_points":True,"weights":SHARED_WEIGHTS},
        "v8_grid":{"neighbors":NEIGHBORS,"direct_cap":DIRECT_CAPS,"reference_bonus":REFERENCE_BONUSES,"weights":V8_WEIGHTS},
        "settings":plan})
    csv_write(out/"parameters.csv",plan)
    data,article_tags,ranker,identity=inputs()
    ids,allowed,historical,bm25,dense=fixed_routes(DIRECTORY_RUN,CACHE,data,identity)
    tags=final_bert_tags(ids,identity)
    refs=reference_map(data,ids)
    assert len(ids)==308 and sum(map(len,refs.values()))==512
    assert all(len(b)<=1000 and len(d)<=1000 for b,d in zip(bm25,dense))
    assert all({a for route in (b,d) for a,_ in route}<=allowed[qid] for qid,b,d in zip(ids,bm25,dense))
    # Cache identity has been validated by fixed_routes, including the directory digest.
    history_rankings={r["query_id"]:[x["article_id"] for x in r["ranking"][:10]]
                      for r in read_jsonl(DIRECTORY_RUN/"retrieval/rankings.jsonl")}
    cap_index={cap:i for i,cap in enumerate(V3_CAPS)}
    v3count=sum(r["version"]=="v3+domain" for r in plan)
    v3w=SHARED_WEIGHTS
    values=np.zeros((200,len(ids),4),dtype=np.float64)
    top10=[[None for _ in ids] for _ in plan]
    neighbor_use=[]
    default_index=next(i for i,r in enumerate(plan) if r["version"]=="v8" and
                       (r["neighbors"],r["direct_cap"],r["reference_bonus"],weight(r))==(216,1,4,DEFAULT_WEIGHTS))
    default_replay=0
    direct_reference_checks=0
    for qi,(qid,bm,de) in enumerate(zip(ids,bm25,dense)):
        overlap=Counter(aid for tag in tags[qid] for aid in ranker.article_postings.get(tag,()) if aid in allowed[qid])
        v3ranks={}
        for cap in V3_CAPS:
            scored=[(aid,float(count if cap is None else min(count,cap))) for aid,count in overlap.items()]
            v3ranks[cap]=sorted(scored,key=lambda x:(-x[1],x[0]))[:POOL]
        # Check the original uncapped v3 implementation for representative queries.
        if qi in (0,1,100,200,307):
            assert v3ranks[None]==tag_overlap_topk(tags[qid],article_tags,POOL,allowed_ids=allowed[qid])
            direct_reference_checks+=1
        for cap in V3_CAPS:
            fused=exact_fusion(bm,de,v3ranks[cap],v3w)
            for wi,ranking in enumerate(fused):
                ei=cap_index[cap]*len(v3w)+wi
                values[ei,qi]=metric(ranking,refs[qid]);top10[ei][qi]=ranking
            if qi==0:
                for w,ranking in zip(v3w,fused):
                    assert ranking==weighted_rrf([bm,de,v3ranks[cap]],list(w),10)
        prepared=ranker.prepare(tags[qid],list(NEIGHBORS),curves=("cap-1","cap-2"),bonus_modes=("frequency",),allowed_ids=allowed[qid])
        neighbor_use.append(len(prepared.neighbor_matches))
        for k,d,b in product(NEIGHBORS,DIRECT_CAPS,REFERENCE_BONUSES):
            label_ranks=prepared.topk(BonusConfig(f"cap-{d}",k,b,"frequency"),POOL)
            fused=exact_fusion(bm,de,label_ranks,V8_WEIGHTS)
            for wi,ranking in enumerate(fused):
                ei=v3count+((NEIGHBORS.index(k)*len(DIRECT_CAPS)+DIRECT_CAPS.index(d))*len(REFERENCE_BONUSES)+REFERENCE_BONUSES.index(b))*len(V8_WEIGHTS)+wi
                assert (plan[ei]["neighbors"],plan[ei]["direct_cap"],plan[ei]["reference_bonus"],weight(plan[ei]))==(k,d,b,V8_WEIGHTS[wi])
                values[ei,qi]=metric(ranking,refs[qid]);top10[ei][qi]=ranking
            if qi==0:
                for w,ranking in zip(V8_WEIGHTS,fused):assert ranking==weighted_rrf([bm,de,label_ranks],list(w),10)
        assert [a for a,_ in top10[default_index][qi]]==history_rankings[qid]
        default_replay+=1
        if (qi+1)%25==0 or qi+1==len(ids):print(f"[200-settings] evaluated {qi+1}/{len(ids)} questions",flush=True)
    results=[]
    for i,r in enumerate(plan):
        av=values[i].mean(axis=0)
        results.append({**r,"query_count":len(ids),"hit_at_1_count":int(values[i,:,0].sum()),"hit_at_10_count":int(values[i,:,1].sum()),
                        "hit_at_1":float(av[0]),"hit_at_10":float(av[1]),"recall_at_10":float(av[2]),"ndcg_at_10":float(av[3])})
    v3=results[:v3count];v8=results[v3count:]
    assert len(v3)==40 and len(v8)==160
    for k in ("hit_at_1_count","hit_at_10_count","recall_at_10","ndcg_at_10"):
        assert abs(results[default_index][k]-historical["selected_fusion"][k])<1e-10
    csv_write(out/"v3_40_results.csv",v3);csv_write(out/"v8_160_results.csv",v8);csv_write(out/"all_200_results.csv",results)
    zero=[i for i,r in enumerate(results) if r["label_weight"]==0]
    assert len(zero)==25
    assert all(np.array_equal(values[i],values[zero[0]]) for i in zero)
    assert all(top10[i]==top10[zero[0]] for i in zero)
    perquery=[]
    for ei,r in enumerate(results):
        for qi,qid in enumerate(ids):
            h1,h10,re,nd=values[ei,qi]
            perquery.append({"experiment_id":r["experiment_id"],"version":r["version"],"query_id":qid,
                             "reference_ids":";".join(sorted(refs[qid])),"directory_article_count":len(allowed[qid]),
                             "hit_at_1":int(h1),"hit_at_10":int(h10),"recall_at_10":float(re),"ndcg_at_10":float(nd),
                             "top10_article_ids":";".join(a for a,_ in top10[ei][qi])})
    csv_write(out/"per_query_results.csv",perquery)
    np.savez_compressed(out/"per_query_metrics.npz",experiment_ids=np.asarray([r["experiment_id"] for r in results]),query_ids=np.asarray(ids),
                        columns=np.asarray(["hit_at_1","hit_at_10","recall_at_10","ndcg_at_10"]),values=values)
    keyfiles=[Path(__file__),DIRECTORY_RUN/"domain_routes.jsonl",DIRECTORY_RUN/"final_metrics.json",CACHE/"fixed_routes.json",CACHE/"fixed_routes.jsonl",
              RUNS/"final-comparison-20261108-234822-229813/v3/final_query_tags.json",
              RUNS/"version-comparison-20261108-233025-511202/v3/tagger/concept_labels.json",
              ROOT/"artifacts/concept-comparison/paired-review-v3-55348a-1235q/article-only/weak_labels.jsonl",
              ROOT/"src/legal_stage_class/reference_bonus.py",ROOT/"src/legal_stage_class/retrieval.py"]
    csv_write(out/"source_manifest.csv",[{"path":p.relative_to(ROOT).as_posix(),"bytes":p.stat().st_size,"sha256":hashlib.sha256(p.read_bytes()).hexdigest()} for p in keyfiles])
    winners={}
    for name,rr in [("v3",v3),("v8",v8)]:
        winners[name]={"best_hit10":ranked(rr)[0],"best_hit1":sorted(rr,key=lambda r:(-r["hit_at_1_count"],-r["hit_at_10_count"],-r["ndcg_at_10"],r["experiment_id"]))[0]}
    summary={"date":"2026-11-20","budget":{"v3":40,"v8":160,"total":200},"query_count":len(ids),"reference_pairs":512,
             "identity":identity,"directory":historical["directory"],"dense_source":historical["dense_source"],
             "fixed":{"threshold":.75,"rrf_constant":60,"candidate_k_per_route":1000,"return_k":10},
             "winners":winners,"v8_historical_default":results[default_index],
             "verification":{"historical_v8_top10_exact_queries":default_replay,"uncapped_v3_original_implementation_checks":direct_reference_checks,
                             "vectorized_fusion_original_implementation_checks":(len(V3_CAPS)*len(v3w)+len(NEIGHBORS)*len(DIRECT_CAPS)*len(REFERENCE_BONUSES)*len(V8_WEIGHTS)),
                             "shared_zero_tag_configurations":len(zero),"zero_tag_outputs_identical":True,
                             "api_requests":0,"new_training_runs":0},
             "evaluation_note":"Retrospective final-set tuning. The grid is fixed before this replay, but this final set has been used in prior tuning; no independent test claim.",
             "results":results}
    write_json(out/"summary.json",summary)
    print(json.dumps({"output":str(out),"budget":summary["budget"],"winners":winners,"verification":summary["verification"]},ensure_ascii=False,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir",type=Path,default=RUNS/f"v3-v8-domain-integer-weights-{datetime.now():%Y%m%d-%H%M%S}")
    args=p.parse_args()
    evaluate(args.output_dir.resolve())


if __name__=="__main__":
    main()
