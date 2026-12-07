"""Recompute quality and latency from the archived final rankings."""

import csv
import json
import sys
from pathlib import Path
from statistics import quantiles

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from legal_stage_class.metrics import evaluate


def main():
    with (ROOT / "docs/final_rankings.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    query_set = ROOT / "configs/stard_final_308_v6.json"
    ids = json.loads(query_set.read_text(encoding="utf-8"))["query_ids"]
    if [row["query_id"] for row in rows] != ids:
        raise ValueError("Rankings do not match the final query list")
    gold = {}
    for row in rows:
        gold[row["query_id"]] = set(row["relevant"].split())
    print(f"{len(rows)} queries, {sum(map(len, gold.values()))} relevant query-article pairs")
    print("Method              Hit@1   Hit@10  Recall@10  nDCG@10   P50(s)  P95(s)")
    for arm in ("baseline_hybrid", "jev_pre_route", "jev_post_rerank", "ref142_local"):
        rankings = {}
        seconds = []
        for row in rows:
            ranking = row[arm].split()
            if len(ranking) != 10 or len(set(ranking)) != 10:
                raise ValueError(f"Invalid {arm} ranking for query {row['query_id']}")
            rankings[row["query_id"]] = ranking
            seconds.append(float(row[arm + "_seconds"]))
        scores = evaluate(rankings, gold)
        cuts = quantiles(seconds, n=100, method="inclusive")
        print(f"{arm:18} {scores['hit_at_1']:6.2%}  {scores['hit_at_10']:6.2%}"
              f"    {scores['recall_at_10']:6.2%}   {scores['ndcg_at_10']:6.2%}"
              f"   {cuts[49]:6.2f}  {cuts[94]:6.2f}")


if __name__ == "__main__":
    main()
