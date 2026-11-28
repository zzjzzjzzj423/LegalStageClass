"""Fine-tune a Chinese BERT multi-label concept tagger from local weak labels.

Run from the repository with the package on PYTHONPATH or installed:

    python scripts/train_tagger.py \
        --dataset data/processed/stard/<dataset_hash> \
        --weak-labels artifacts/concepts/article-query/weak_labels.jsonl \
        --vocab artifacts/concepts/concept_vocab.json \
        --output artifacts/concepts/article-only/tagger

The default combines article and tune_train query labels. The checkpoint
records the dataset, training query IDs, and concept ID order.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import uuid
from collections import Counter
from pathlib import Path

from legal_stage_class.concepts import ARTICLE_ONLY, ARTICLE_QUERY, CONCEPT_PIPELINES, load_concept_vocab, load_weak_labels
from legal_stage_class.data import tune_train_queries
from legal_stage_class.util import read_jsonl, write_json


def _validation_split(rows: list[dict], fraction: float, seed: int) -> tuple[list[dict], list[dict]]:
    if not fraction:
        return rows, []
    key = "query_id" if any("query_id" in row for row in rows) else "article_id"
    candidates = [row for row in rows if key in row]
    random.Random(seed).shuffle(candidates)
    count = min(len(candidates) - 1, int(len(candidates) * fraction))
    validation = candidates[:count]
    held_out = {row[key] for row in validation}
    return [row for row in rows if row.get(key) not in held_out], validation


def _refinement_split(
    args: argparse.Namespace, concept_ids: list[str], rows: list[dict],
) -> tuple[list[dict], list[dict], str]:
    parent = json.loads((args.refine_from / "concept_labels.json").read_text(encoding="utf-8"))
    if (
        not isinstance(parent, dict)
        or args.pipeline != ARTICLE_QUERY
        or parent.get("pipeline") != args.pipeline
        or parent.get("dataset_hash") != args.dataset.name
        or parent.get("concept_ids") != concept_ids
        or not isinstance(parent.get("model_id"), str)
        or "refinement" in parent
    ):
        raise ValueError("--refine-from requires a first-stage checkpoint for the same dataset and vocabulary")
    query_rows = [row for row in rows if "query_id" in row]
    training_ids = parent.get("training_query_ids")
    if not isinstance(training_ids, list) or not training_ids or not all(isinstance(q, str) for q in training_ids):
        raise ValueError("first-stage checkpoint must record its training query IDs")
    training_ids = set(training_ids)
    training_queries = [row for row in query_rows if row["query_id"] in training_ids]
    random.Random(args.seed).shuffle(query_rows)
    validation_rows = [row for row in query_rows if row["query_id"] not in training_ids]
    validation = parent.get("validation")
    if (
        len(training_queries) != len(training_ids)
        or not validation_rows
        or not isinstance(validation, dict)
        or validation.get("split") != "tune_train_holdout"
        or validation.get("rows") != len(validation_rows)
    ):
        raise ValueError("current query labels must match the first-stage training and validation split")
    articles = [row for row in rows if "article_id" in row]
    sampled_articles = random.Random(27).sample(articles, min(1024, len(articles)))
    return sampled_articles + training_queries, validation_rows, parent["model_id"]


def _validation_metrics(probabilities, targets, baseline_index: int) -> dict:
    top1 = probabilities.argmax(dim=1)
    best = {"threshold": 0.5, "micro_f1": -1.0}
    positive_count = targets.sum().item()
    for step in range(1, 20):
        threshold = step / 20
        predicted = probabilities >= threshold
        true_positives = (predicted & targets).sum().item()
        predicted_count = predicted.sum().item()
        micro_f1 = 2 * true_positives / max(1, predicted_count + positive_count)
        if micro_f1 > best["micro_f1"]:
            best = {
                "threshold": threshold,
                "micro_f1": micro_f1,
                "micro_precision": true_positives / max(1, predicted_count),
                "micro_recall": true_positives / max(1, positive_count),
                "queries_with_labels": predicted.any(dim=1).sum().item(),
            }
    return {
        **best,
        "rows": len(targets),
        "distinct_top1_labels": top1.unique().numel(),
        "top1_hit_rate": targets.gather(1, top1[:, None]).float().mean().item(),
        "most_frequent_label_hit_rate": targets[:, baseline_index].float().mean().item(),
        "mean_score_std": probabilities.std(dim=0, unbiased=False).mean().item(),
    }


def _train(args: argparse.Namespace, concept_ids: list[str], rows: list[dict]) -> None:
    try:
        import torch
        from torch.nn import functional as F
        from torch.utils.data import DataLoader
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    except ImportError as exc:
        raise RuntimeError("install torch and transformers to train the BERT tagger") from exc

    model_source = args.model
    refinement = {}
    if args.refine_from is not None:
        train_rows, validation_rows, parent_id = _refinement_split(args, concept_ids, rows)
        model_source = str(args.refine_from.resolve())
        refinement["refinement"] = {
            "parent_model_id": parent_id,
            "epochs": args.epochs,
            "learning_rate": args.learning_rate,
        }
    else:
        train_rows, validation_rows = _validation_split(rows, args.eval_split, args.seed)
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(model_source)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_source, num_labels=len(concept_ids), problem_type="multi_label_classification",
    ).to(device)
    backbone = model.base_model
    if model.config.model_type == "bert":
        backbone.embeddings.requires_grad_(False)
        for layer in backbone.encoder.layer[:-4]:
            layer.requires_grad_(False)
        if backbone.pooler is not None:
            backbone.pooler.requires_grad_(False)
    index = {concept_id: idx for idx, concept_id in enumerate(concept_ids)}

    def collate(batch):
        inputs = tokenizer([row["text"] for row in batch], truncation=True, max_length=args.max_length,
                           padding=True, return_tensors="pt")
        labels = torch.zeros((len(batch), len(concept_ids)))
        for row_index, row in enumerate(batch):
            for concept_id in row["concepts"]:
                labels[row_index, index[concept_id]] = 1.0
        weights = torch.tensor([8.0 if "query_id" in row else 1.0 for row in batch])
        return inputs, labels, weights

    train_loader = DataLoader(train_rows, batch_size=args.batch_size, shuffle=True, collate_fn=collate,
                              generator=torch.Generator().manual_seed(args.seed))
    steps = math.ceil(len(train_loader) * args.epochs)
    encoder_parameters = [p for p in backbone.parameters() if p.requires_grad]
    encoder_ids = {id(p) for p in encoder_parameters}
    head_parameters = [p for p in model.parameters() if p.requires_grad and id(p) not in encoder_ids]
    optimizer = torch.optim.AdamW([
        {"params": encoder_parameters, "lr": args.learning_rate},
        {"params": head_parameters, "lr": 5 * args.learning_rate},
    ], weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(steps * 0.06), num_training_steps=steps)
    use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda and not use_bf16)
    print(f"[train] device={device} train={len(train_rows)} validation={len(validation_rows)}", flush=True)
    model.train()
    step = 0
    for _ in range(math.ceil(args.epochs)):
        for inputs, labels, weights in train_loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_cuda):
                logits = model(**inputs.to(device)).logits
            logits, labels, weights = logits.float(), labels.to(device), weights.to(device)
            # Suppress gradients from the many easy negatives in each multi-label target.
            negative_probability = (logits.sigmoid() - 0.05).clamp_min(0)
            negative_loss = -torch.log1p(-negative_probability) * negative_probability.detach().pow(4)
            positive_loss = -F.logsigmoid(logits)
            example_loss = (labels * positive_loss + (1 - labels) * negative_loss).mean(dim=1)
            loss = (example_loss * weights).sum() / weights.sum()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= previous_scale:
                scheduler.step()
            step += 1
            if step == 1 or step % 50 == 0 or step == steps:
                print(f"[train] {args.pipeline} {step}/{steps}: loss={loss.item():.4f}", flush=True)
            if step == steps:
                break

    validation = None
    if validation_rows:
        validation_loader = DataLoader(validation_rows, batch_size=args.batch_size, collate_fn=collate)
        model.eval()
        scores, targets = [], []
        with torch.inference_mode():
            for inputs, labels, _ in validation_loader:
                scores.append(model(**inputs.to(device)).logits.float().sigmoid().cpu())
                targets.append(labels.bool())
        probabilities = torch.cat(scores)
        if not torch.isfinite(probabilities).all():
            raise RuntimeError("BERT produced non-finite validation scores")
        row_type = "query_id" if "query_id" in validation_rows[0] else "article_id"
        frequencies = Counter(label for row in train_rows if row_type in row for label in row["concepts"])
        baseline_index = index[frequencies.most_common(1)[0][0]] if frequencies else 0
        validation = _validation_metrics(probabilities, torch.cat(targets), baseline_index)
        validation["split"] = "tune_train_holdout" if row_type == "query_id" else "article_holdout"
        print(f"[train] validation {json.dumps(validation)}", flush=True)
        if (validation["rows"] >= 20 and validation["distinct_top1_labels"] == 1
                and validation["mean_score_std"] < 0.001):
            raise RuntimeError("BERT predictions collapsed to a nearly constant label on validation")

    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    training_query_ids = sorted(row["query_id"] for row in train_rows if "query_id" in row)
    write_json(args.output / "concept_labels.json", {
        "concept_ids": concept_ids,
        "pipeline": args.pipeline,
        "model_id": uuid.uuid4().hex,
        "max_length": args.max_length,
        "training_articles": len(train_rows) - len(training_query_ids),
        "training_query_ids": training_query_ids,
        "dataset_hash": args.dataset.name if args.dataset is not None else None,
        "prediction_threshold": validation["threshold"] if validation else 0.5,
        "validation": validation,
        **refinement,
    })
    print(f"saved {args.pipeline} tagger to {args.output}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pipeline", choices=CONCEPT_PIPELINES, default=ARTICLE_QUERY,
                        help="training data variant (default: %(default)s)")
    parser.add_argument("--weak-labels", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, help="processed dataset (required for article-query)")
    parser.add_argument("--model", default="bert-base-chinese")
    parser.add_argument("--refine-from", type=Path,
                        help="first-stage tagger checkpoint whose training and validation query split is reused")
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-split", type=float, default=0.0,
                        help="optional validation fraction of tune_train queries, or articles in article-only mode")
    args = parser.parse_args(argv)
    try:
        if (not math.isfinite(args.epochs) or args.epochs <= 0 or args.batch_size < 1 or args.max_length < 1
                or not math.isfinite(args.learning_rate) or args.learning_rate <= 0):
            raise ValueError("epochs, batch size, max length, and learning rate must be positive")
        if not 0 <= args.eval_split < 1:
            raise ValueError("--eval-split must be in [0, 1)")
        if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
            raise ValueError(f"use a new or empty model output directory: {args.output}")
        concepts = load_concept_vocab(args.vocab)
        concept_ids = sorted(concept["concept_id"] for concept in concepts)
        if not concept_ids or len(set(concept_ids)) != len(concept_ids):
            raise ValueError("vocabulary must contain nonempty, unique concept IDs")
        rows = load_weak_labels(args.weak_labels, concepts, args.pipeline)
        if args.pipeline == ARTICLE_QUERY:
            if args.dataset is None:
                raise ValueError("--dataset is required for article-query training")
            splits = json.loads((args.dataset / "splits.json").read_text(encoding="utf-8"))
            queries = tune_train_queries(read_jsonl(args.dataset / "queries.jsonl"), splits)
            train_text = {query["query_id"]: query["text"] for query in queries}
            for row in rows:
                if "query_id" in row and train_text.get(row["query_id"]) != row["text"]:
                    raise ValueError(f"query_id={row['query_id']} is not a matching tune_train query")
        _train(args, concept_ids, rows)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
