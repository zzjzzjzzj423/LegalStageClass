"""Measure label output on the original 123 held-out queries before final evaluation."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from evaluate_labels_v5 import BASELINE, ROOT, V3, metrics, read_json
from legal_stage_class.concepts import ARTICLE_ONLY, ARTICLE_QUERY, BertTagger, load_concept_vocab, load_weak_labels
from legal_stage_class.data import load_dataset
from legal_stage_class.retrieval import tag_overlap_topk, weighted_rrf
from legal_stage_class.util import read_jsonl, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--labels",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():
        p.error("choose a new validation output")
    os.environ.setdefault("HF_HUB_OFFLINE","1")
    vocab=args.labels/"concept_vocab.json"
    concepts=load_concept_vocab(vocab)
    tagger=BertTagger(concepts,args.model,pipeline=ARTICLE_QUERY,threshold=None)
    data=load_dataset(ROOT/"data/processed/stard"/tagger.dataset_hash)
    ids=sorted(set(data["splits"]["tune_train"])-set(tagger.training_query_ids))
    inputs={row["query_id"]:row for row in read_jsonl(BASELINE/"v3/rrf-weight-sweep/validation_rank_inputs.jsonl")}
    if len(ids)!=123 or inputs.keys()!=set(ids) or set(ids)&set(data["splits"]["final"]):
        raise ValueError("checkpoint must have the same held-out queries as v3")
    refs={qid:set() for qid in ids}
    for row in data["qrels"]:
        if row["query_id"] in refs and row["relevance"]>0:
            refs[row["query_id"]].add(row["article_id"])
    texts={row["query_id"]:row["text"] for row in data["queries"] if row["query_id"] in refs}

    def corpus_labels(bundle, vocabulary):
        return {row["article_id"]:set(row["concepts"])
                for row in load_weak_labels(bundle/"article-only/weak_labels.jsonl",vocabulary,ARTICLE_ONLY)}

    old_articles=corpus_labels(V3,load_concept_vocab(V3/"concept_vocab.json"))
    articles=corpus_labels(args.labels,concepts)
    old=[tag_overlap_topk(set(inputs[qid]["tags"]),old_articles,1000) for qid in ids]
    bm25=[inputs[qid]["bm25"] for qid in ids]

    def score(ranks):
        return {"label_only":metrics(ids,ranks,refs),
                "bm25_plus_label":metrics(ids,[weighted_rrf([a,b],[.8,.2],10,60) for a,b in zip(bm25,ranks,strict=True)],refs),
                "tag_top_1000_hit_count":sum(bool(refs[qid]&{aid for aid,_ in row}) for qid,row in zip(ids,ranks,strict=True))}

    classes=[c["concept_id"] for c in tagger.concepts]
    probabilities=[]
    for start in range(0,len(ids),24):
        probabilities.extend(tagger.score_batch([texts[qid] for qid in ids[start:start+24]])[0])
    rows=[]
    for threshold in sorted({tagger.threshold,.35,.45,.55,.65,.75,.85,.9,.95}):
        labels=[{classes[i] for i,p in enumerate(probs) if p>=threshold} or {classes[int(probs.argmax())]} for probs in probabilities]
        ranks=[tag_overlap_topk(tags,articles,1000) for tags in labels]
        rows.append({"threshold":threshold,"mean_tags":sum(map(len,labels))/len(ids),**score(ranks)})
    result={"dataset_hash":tagger.dataset_hash,"model_id":tagger.model_id,"query_count":len(ids),"default_threshold":tagger.threshold,
            "v3":score(old),"v5":rows,"note":"BM25 + labels is a local validation diagnostic; no Dense request was made."}
    write_json(args.output,result)
    print(json.dumps(result,ensure_ascii=False))


if __name__=="__main__":
    main()
