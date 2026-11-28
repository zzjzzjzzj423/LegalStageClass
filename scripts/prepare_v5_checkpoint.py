"""Initialize a v5 classifier from v3, copying unchanged labels by stable ID."""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT)]

from legal_stage_class.concepts import load_concept_vocab
from legal_stage_class.util import write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--vocab",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():
        p.error("choose a new initialization directory")
    os.environ.setdefault("HF_HUB_OFFLINE","1")
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    source=json.loads((args.source/"concept_labels.json").read_text(encoding="utf-8"))
    vocab=json.loads(args.vocab.read_text(encoding="utf-8"))
    if source["pipeline"]!="article-query" or source["dataset_hash"]!=vocab["source"]["dataset_hash"]:
        raise ValueError("source checkpoint and v5 vocabulary must belong to the same dataset")
    ids=sorted(row["concept_id"] for row in load_concept_vocab(args.vocab))
    old_columns={cid:i for i,cid in enumerate(source["concept_ids"])}
    model=AutoModelForSequenceClassification.from_pretrained(args.source,local_files_only=True)
    if model.config.model_type!="bert" or model.num_labels!=len(old_columns):
        raise ValueError("source must be the original BERT multilabel classifier")
    torch.manual_seed(42)
    head=torch.nn.Linear(model.classifier.in_features,len(ids))
    model._init_weights(head)
    with torch.no_grad():
        for i,cid in enumerate(ids):
            if cid in old_columns:
                head.weight[i].copy_(model.classifier.weight[old_columns[cid]])
                head.bias[i].copy_(model.classifier.bias[old_columns[cid]])
            else:
                head.bias[i].fill_(-1.0)
    model.classifier=head
    model.num_labels=len(ids)
    model.config.num_labels=len(ids)
    args.output.mkdir(parents=True,exist_ok=False)
    model.save_pretrained(args.output)
    AutoTokenizer.from_pretrained(args.source,local_files_only=True).save_pretrained(args.output)
    write_json(args.output/"concept_labels.json",{**{k:v for k,v in source.items() if k!="refinement"},
               "concept_ids":ids,"model_id":uuid.uuid4().hex,"initialized_from":source["model_id"]})
    print(f"[labels] initialized {sum(cid in old_columns for cid in ids)}/{len(ids)} labels from v3; ready for v5 training")


if __name__=="__main__":
    main()
