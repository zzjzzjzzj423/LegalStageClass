"""Compare v3 and v5 labels with identical BM25, Dense, TagOverlap and RRF."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

import numpy as np

from legal_stage_class.concepts import ARTICLE_ONLY, load_concept_vocab, load_weak_labels, read_tag_map
from legal_stage_class.data import load_dataset
from legal_stage_class.embedding_cache import corpus_cache_identity
from legal_stage_class.metrics import evaluate
from legal_stage_class.retrieval import tag_overlap_topk, weighted_rrf
from legal_stage_class.util import read_jsonl, write_json, write_jsonl


BASELINE = ROOT / "artifacts/query-tagging/final-comparison-20261108-234822-229813"
V3 = ROOT / "artifacts/concept-comparison/paired-review-v3-55348a-1235q"
DEFAULT = (.4,.4,.2)
POOL, FINAL, RRF_CONSTANT = 1000, 10, 60


def parse_weights(value):
    try:
        weights = tuple(map(float,value.split(",")))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("use numeric BM25,Dense,Label weights") from exc
    if len(weights)!=3 or any(not math.isfinite(w) or w<0 for w in weights) or sum(weights)<=0:
        raise argparse.ArgumentTypeError("provide three non-negative weights with positive sum")
    return weights


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def labels_and_rankings(dataset, vocab, predictions, ids):
    concepts = load_concept_vocab(vocab)
    article_rows = load_weak_labels(vocab.parent/"article-only/weak_labels.jsonl",concepts,ARTICLE_ONLY)
    article_text = {row["article_id"]:f"{row['name']}\n{row['content']}" for row in dataset["corpus"]}
    if len(article_rows)!=len(article_text) or any(article_text.get(row["article_id"])!=row["text"] for row in article_rows):
        raise ValueError("article labels do not match the dataset")
    articles = {row["article_id"]:set(row["concepts"]) for row in article_rows}
    queries, meta = read_tag_map(predictions)
    required = {"dataset_hash":dataset["dataset_hash"],"kind":"queries","split":"final","pipeline":"article-query","tagger_kind":"bert"}
    if not meta or not meta.get("model_id") or any(meta.get(k)!=v for k,v in required.items()) or queries.keys()!=set(ids):
        raise ValueError("query labels must be BERT predictions on this final split")
    known = {c["concept_id"] for c in concepts}
    if any(not tags or not tags<=known for tags in queries.values()) or any(not tags for tags in articles.values()):
        raise ValueError("labels must be nonempty and match the supplied vocabulary")
    return articles,queries,meta,[tag_overlap_topk(queries[qid],articles,POOL) for qid in ids]


def cached_dense(dataset, ids, sources):
    key, identity = corpus_cache_identity(dataset["dataset_hash"],dataset["corpus"],endpoint=sources["endpoint"],model=sources["model"])
    if identity!=sources["corpus_identity"] or key!=sources["corpus_cache_key"] or ids!=sources["query_ids"]:
        raise ValueError("cached BGE vectors do not match the dataset or final split")
    cache = ROOT/".cache/legal-stage-class"
    path, dim = cache/f"{key}.f32", sources["vector_dimension"]
    corpus = dataset["corpus"]
    if path.stat().st_size!=len(corpus)*dim*4:
        raise ValueError("corpus vector file has wrong size")
    vec = np.memmap(path,mode="r",dtype="<f4",shape=(len(corpus),dim)).astype(np.float64)
    qpath = Path(sources["query_vectors_path"])
    if not qpath.is_file():
        qpath = cache/qpath.name
    query = np.load(qpath,allow_pickle=False).astype(np.float64)
    if query.shape!=(len(ids),dim):
        raise ValueError("query vectors have wrong shape")
    vec /= np.maximum(np.linalg.norm(vec,axis=1,keepdims=True),1e-12)
    query /= np.maximum(np.linalg.norm(query,axis=1,keepdims=True),1e-12)
    aid = np.array([row["article_id"] for row in corpus])
    order = np.argsort(np.argsort(aid))
    return [[(aid[j].item(),float(row[j])) for j in np.lexsort((order,-row))[:POOL]]
            for start in range(0,len(ids),32) for row in query[start:start+32] @ vec.T]


def fuse(bm25,dense,tags,weights):
    return [weighted_rrf([a,b,c],list(weights),FINAL,RRF_CONSTANT) for a,b,c in zip(bm25,dense,tags,strict=True)]


def metrics(ids, rows, refs):
    ranked = {qid:[aid for aid,_ in row[:FINAL]] for qid,row in zip(ids,rows,strict=True)}
    result = evaluate(ranked,refs)
    result.pop("per_query")
    h10 = sum(bool(refs[qid]&set(row)) for qid,row in ranked.items())
    return {**result,"hit_at_1_count":round(result["hit_at_1"]*len(ids)),"hit_at_10_count":h10,"hit_at_10":h10/len(ids)}


def diagnostics(ids, article_tags, query_tags, tag_ranks, refs):
    counts = Counter(len(query_tags[qid]&article_tags[aid]) for qid in ids for aid in refs[qid])
    return {"distinct_predicted_labels":len(set().union(*query_tags.values())),
            "mean_query_labels":sum(map(len,query_tags.values()))/len(ids),"pairs_by_shared_count":dict(sorted(counts.items())),
            "queries_with_any_shared_reference_label":sum(any(query_tags[qid]&article_tags[aid] for aid in refs[qid]) for qid in ids),
            "median_top_tie_size_within_candidate_cap":median([sum(s==row[0][1] for _,s in row) if row else 0 for row in tag_ranks]),
            "queries_with_reference_in_tag_top_1000":sum(bool(refs[qid]&{aid for aid,_ in row}) for qid,row in zip(ids,tag_ranks,strict=True))}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--vocab",type=Path,required=True)
    p.add_argument("--predictions",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--tag-weights",type=parse_weights,default=DEFAULT)
    args=p.parse_args()
    if (args.output/"metrics.json").exists():
        p.error("choose a new evaluation output directory")
    ds=load_dataset(args.dataset)
    ids=ds["splits"]["final"]
    refs={qid:set() for qid in ids}
    for row in ds["qrels"]:
        if row["query_id"] in refs and row["relevance"]>0:
            refs[row["query_id"]].add(row["article_id"])
    if any(not value for value in refs.values()):
        raise ValueError("every final query must have a reference article")
    v3=labels_and_rankings(ds,V3/"concept_vocab.json",BASELINE/"v3/final_query_tags.json",ids)
    v5=labels_and_rankings(ds,args.vocab,args.predictions,ids)
    src=read_json(BASELINE/"dense_sources.json")
    dense=cached_dense(ds,ids,src)
    by_id={row["query_id"]:row["ranking"] for row in read_jsonl(BASELINE/"common_bm25_rankings.jsonl")}
    if by_id.keys()!=set(ids):
        raise ValueError("BM25 rankings do not cover final")
    bm25=[by_id[qid] for qid in ids]
    baseline_replay=fuse(bm25,dense,v3[3],DEFAULT)
    historical=read_jsonl(BASELINE/"v3/retrieval/rankings.jsonl")
    prior={row["query_id"]:[v["article_id"] for v in row["ranking"]] for row in historical}
    if any([aid for aid,_ in row]!=prior[qid] for qid,row in zip(ids,baseline_replay,strict=True)):
        raise RuntimeError("cached replay differs from the saved v3 baseline")
    weights_list=dict.fromkeys((args.tag_weights,DEFAULT,(.03,.94,.03),(.10,.78,.12),(.22,.44,.34)))
    weight_rows=[]
    for w in weights_list:
        weight_rows.append({"weights":w,"v3":metrics(ids,fuse(bm25,dense,v3[3],w),refs),"v5":metrics(ids,fuse(bm25,dense,v5[3],w),refs)})
    selected=fuse(bm25,dense,v5[3],args.tag_weights)
    result={"query_count":len(ids),"candidate_k":POOL,"rrf_constant":RRF_CONSTANT,"fusion_weights":args.tag_weights,
            "selected":metrics(ids,selected,refs),"same_weights_comparisons":weight_rows,
            "v3_label_only":metrics(ids,v3[3],refs),"v5_label_only":metrics(ids,v5[3],refs),
            "v3_labels":diagnostics(ids,v3[0],v3[1],v3[3],refs),"v5_labels":diagnostics(ids,v5[0],v5[1],v5[3],refs),
            "tagger":v5[2],"historical_v3_replay_exact":True,"dense_model":src["model"],"api_requests":0}
    write_json(args.output/"metrics.json",result)
    write_jsonl(args.output/"rankings.jsonl",({"query_id":qid,"ranking":[{"article_id":aid,"rank":i,"score":score}
                for i,(aid,score) in enumerate(row,1)]} for qid,row in zip(ids,selected,strict=True)))
    write_jsonl(args.output/"tag_rankings.jsonl",({"query_id":qid,"ranking":row} for qid,row in zip(ids,v5[3],strict=True)))
    print(json.dumps({k:result[k] for k in ("selected","v3_label_only","v5_label_only","v3_labels","v5_labels","same_weights_comparisons")},ensure_ascii=False))


if __name__=="__main__":
    main()
