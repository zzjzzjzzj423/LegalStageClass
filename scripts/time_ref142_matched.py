import json
import time
import numpy as np
import torch
import run_tag_retrieval_v8 as v
import run_tag_retrieval_v7 as base
from legal_stage_class.concepts import BertTagger, load_concept_vocab
from legal_stage_class.data import load_dataset
from legal_stage_class.util import digest
from legal_stage_class.retrieval import weighted_rrf

root = v.ROOT
meta = v.read_json(base.DEFAULT_MODEL / "concept_labels.json")
ids = v.read_json(v.SHARED_FINAL)["query_ids"]
data, _, label_ranker, identity = base.inputs()
assert data["splits"]["final"] == ids
torch.set_num_threads(4)
tagger = BertTagger(load_concept_vocab(base.DEFAULT_LABELS/"concept_vocab.json"), base.DEFAULT_MODEL, threshold=None, pipeline=meta["pipeline"])
tagger._ensure_loaded()
nav = v.LocalBgeNavigator(v.FILE_DOMAINS,str(v.MODEL_DIR),data["laws"])
nav.warm()
torch.cuda.synchronize()
bm = v.BM25(data["corpus"])
questions = {r["query_id"]:r["text"] for r in data["queries"]}
aids = np.array([r["article_id"] for r in data["corpus"]])
cache = root / ".cache/legal-stage-class/69bee3ff53b623cd0ecc2c541ea4f0cdd57fb939290b1b3477224fb8954e5a1d.f32"
from legal_stage_class.embedding_cache import EmbeddingCache, corpus_cache_identity
from legal_stage_class.retrieval import cosine_topk
metadata = v.read_json(cache.with_suffix(".json"))["identity"]
key, expected = corpus_cache_identity(metadata["dataset_hash"], data["corpus"], endpoint="local://transformers", model="models/bge-m3", provider="local_bge")
assert key == cache.stem
vectors = EmbeddingCache(cache.parent).load(key, expected, len(aids))
assert vectors is not None and tagger.device == "cuda"
assert next(nav._model.parameters()).device.type == "cpu"
out = root/"artifacts/ref142-matched-timing"
out.mkdir(exist_ok=True)
rows = []
rankings = []
cfg = v.DEFAULT_CONFIG
print("Starting",len(ids),"BERT device",tagger.device,flush=True)
with (out/"queries.jsonl").open("w",encoding="utf8") as f:
    for qid in ids:
        query = questions[qid]
        start = time.perf_counter()
        route = nav.select_domains(query,4,255)
        allowed = {a for law in route["laws"] for a in law["article_ids"]}
        routed = time.perf_counter()
        tags = {r["concept_id"] for r in tagger.predict_batch([query])[0]["labels"]}
        tagged = time.perf_counter()
        sparse = bm.topk(query,v.POOL,allowed_ids=allowed)
        qvec = nav.embed([query],"dense_query_embedding")[0]
        dense = cosine_topk(qvec,data["corpus"],vectors,v.POOL,allowed)
        retrieved = time.perf_counter()
        prepared = label_ranker.prepare(tags,[cfg.neighbors],curves=(cfg.curve,),bonus_modes=(cfg.bonus_mode,),allowed_ids=allowed)
        labels = prepared.topk(cfg,v.POOL)
        ranked = weighted_rrf([sparse,dense,labels],list(v.DEFAULT_WEIGHTS),10)
        torch.cuda.synchronize()
        bm_ranks = {a:i for i,(a,_) in enumerate(sparse,1)}
        de_ranks = {a:i for i,(a,_) in enumerate(dense,1)}
        result = {"query_id":qid, "query":query,"strategy":"bert_ref","domain_route":{k:v for k,v in route.items() if k!="laws"},"allowed_article_count":len(allowed),"shortlist_article_ids":[a for a,s in ranked],"ranking":[{"rank":i,"article_id":a,"score":s,"bm25_rank":bm_ranks.get(a),"dense_rank":de_ranks.get(a)} for i,(a,s) in enumerate(ranked,1)]}
        elapsed = time.perf_counter()-start
        rows.append(elapsed)
        rankings.append(ranked)
        f.write(json.dumps({"id":qid,"seconds":elapsed,"navigation_s":routed-start,"tagger_s":tagged-routed,"bm25_dense_s":retrieved-tagged,"top10":[a for a,s in ranked]})+"\n")
        f.flush()
        if len(rows)%50==0: print(len(rows),flush=True)
summary = dict(n=len(rows),seconds_p50=float(np.percentile(rows,50)),seconds_p95=float(np.percentile(rows,95)),bert_device=tagger.device,torch=torch.__version__,metrics=v.run_metrics(ids,rankings,base.reference_map(data,ids)))
(out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf8")
print(summary)
