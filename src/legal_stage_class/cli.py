from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path

from .concepts import (
    ARTICLE_ONLY,
    ARTICLE_QUERY,
    CONCEPT_PIPELINES,
    BertTagger,
    ConceptTagger,
    load_concept_vocab,
    save_tag_map,
    tag_map_identity,
)
from .data import load_dataset, prepare_stard, tune_train_queries
from dotenv import load_dotenv
from .experiment import ExperimentRunner, RunOptions
from .offline_annotation import add_annotation_arguments, run_annotation
from .util import read_jsonl


def _query_ids(value: str) -> list[str]:
    result = [part.strip() for part in value.split(",") if part.strip()]
    if not result:
        raise argparse.ArgumentTypeError("provide at least one comma-separated query id")
    return result


def _tag_weights(value: str) -> tuple[float, float, float]:
    parts = value.split(",")
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("provide exactly three comma-separated weights, e.g. 0.4,0.4,0.2")
    try:
        weights = (float(parts[0]), float(parts[1]), float(parts[2]))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("weights must be numbers") from exc
    if any(weight < 0 for weight in weights) or sum(weights) <= 0:
        raise argparse.ArgumentTypeError("weights must be non-negative and sum to more than zero")
    return weights


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _query_set(value: str) -> list[str]:
    try:
        config = json.loads(Path(value).read_text(encoding="utf-8"))
        ids = config["query_ids"]
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise argparse.ArgumentTypeError(f"cannot read query_ids from {value}") from exc
    if not isinstance(ids, list) or not ids or any(not isinstance(item, str) or not item.strip() for item in ids):
        raise argparse.ArgumentTypeError(f"{value}: query_ids must be a non-empty list of strings")
    if len(set(ids)) != len(ids):
        raise argparse.ArgumentTypeError(f"{value}: duplicate query IDs")
    return ids


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="legal-stage-class")
    commands = parser.add_subparsers(dest="command", required=True)
    data = commands.add_parser("data", help="normalize STARD and derive law_catalog")
    data_commands = data.add_subparsers(dest="data_command", required=True)
    prepare = data_commands.add_parser("prepare")
    prepare.add_argument("--raw-root", type=Path, required=True)
    prepare.add_argument("--output-root", type=Path, default=Path("data/processed/stard"))
    run = commands.add_parser("run", help="run exactly one independent experiment arm")
    run.add_argument("--dataset", type=Path, required=True)
    run.add_argument(
        "--strategy",
        choices=("baseline_hybrid", "jev_pre_route", "jev_post_rerank", "cross_encoder_rerank", "during_tagging"),
        required=True,
    )
    queries = run.add_mutually_exclusive_group(required=True)
    queries.add_argument("--query-ids", type=_query_ids, help="exact comma-separated bounded query set")
    queries.add_argument("--query-set", dest="query_ids", type=_query_set, help="JSON file with an ordered query_ids list")
    run.add_argument("--run-id", default=None)
    run.add_argument("--run-root", type=Path, default=Path("artifacts/runs"))
    run.add_argument("--top-k", type=int, default=10)
    run.add_argument("--rrf-constant", type=int, default=60)
    run.add_argument("--candidate-k", type=int, default=1000)
    run.add_argument("--route-threshold", type=float, default=0.5)
    run.add_argument("--min-laws", type=int, default=1)
    run.add_argument("--max-laws", type=int, default=20)
    run.add_argument("--jev-batch-size", type=int, default=32)
    run.add_argument("--pre-cost-ceiling-usd", type=float, default=20.0)
    run.add_argument("--legacy-jev", action="store_true", help="use the original full-corpus Jev PRE and POST strategies")
    run.add_argument("--domain-initial-n", type=int, default=4)
    run.add_argument("--choice-max-files", type=int, default=255)
    run.add_argument("--selected-files", type=int, default=2, help="file count for Jev PRE")
    run.add_argument("--post-shortlist-n", type=int, default=30)
    run.add_argument("--dense-backend", choices=("local", "siliconflow"), default="local")
    run.add_argument("--file-domains", type=Path, default=Path("data/processed/file_domains.jsonl"))
    run.add_argument("--navigation-model", default="models/bge-m3")
    run.add_argument("--cache-root", type=Path, default=Path(".cache/legal-stage-class"))
    run.add_argument("--pipeline", choices=CONCEPT_PIPELINES, help="BERT training variant for during_tagging (default: article-only)")
    run.add_argument("--tag-weights", type=_tag_weights, default=(0.4, 0.4, 0.2), help="BM25,Dense,TagOverlap RRF weights")
    run.add_argument("--article-tags", type=Path, default=None, help="article_tags.json produced by `concepts tag`")
    run.add_argument("--article-weak-labels", type=Path, help="existing article-only weak labels for saved-tag retrieval")
    run.add_argument("--query-tags", type=Path, help="final_query_tags.json paired with --article-weak-labels")
    run.add_argument("--concept-vocab", type=Path, default=None, help="concept_vocab.json produced by `concepts annotate`")
    run.add_argument("--tagger-kind", choices=("bert",), default="bert")
    run.add_argument("--bert-model-dir", type=Path, default=None, help="fine-tuned BERT tagger directory")
    run.add_argument("--tag-threshold", type=float, default=0.5)
    acceptance = commands.add_parser("acceptance", help="run baseline, PRE, and POST for exactly three live queries")
    acceptance.add_argument("--dataset", type=Path, required=True)
    acceptance.add_argument("--query-ids", type=_query_ids, required=True)
    acceptance.add_argument("--run-root", type=Path, default=Path("artifacts/runs"))
    acceptance.add_argument("--run-prefix", default="acceptance")
    acceptance.add_argument("--candidate-k", type=int, default=1000)
    acceptance.add_argument("--route-threshold", type=float, default=0.5)
    acceptance.add_argument("--min-laws", type=int, default=1)
    acceptance.add_argument("--max-laws", type=int, default=20)
    acceptance.add_argument("--jev-batch-size", type=int, default=32)
    acceptance.add_argument("--pre-cost-ceiling-usd", type=float, default=20.0)
    acceptance.add_argument("--legacy-jev", action="store_true", help="use the original full-corpus Jev PRE and POST strategies")
    acceptance.add_argument("--domain-initial-n", type=int, default=4)
    acceptance.add_argument("--choice-max-files", type=int, default=255)
    acceptance.add_argument("--selected-files", type=int, default=2)
    acceptance.add_argument("--post-shortlist-n", type=int, default=30)
    acceptance.add_argument(
        "--include-cross-encoder",
        action="store_true",
        help="also run the SiliconFlow Qwen3-Reranker-8B arm",
    )
    acceptance.add_argument("--dense-backend", choices=("local", "siliconflow"), default="local")
    acceptance.add_argument("--file-domains", type=Path, default=Path("data/processed/file_domains.jsonl"))
    acceptance.add_argument("--navigation-model", default="models/bge-m3")
    acceptance.add_argument("--cache-root", type=Path, default=Path(".cache/legal-stage-class"))
    concepts = commands.add_parser("concepts", help="build the concept vocabulary and produce weak labels / tag maps")
    concepts_commands = concepts.add_subparsers(dest="concepts_command", required=True)
    annotate = concepts_commands.add_parser("annotate", help="build the vocabulary and both training sets from the local taxonomy")
    add_annotation_arguments(annotate)
    tag_queries = concepts_commands.add_parser("tag-queries", help="predict labels for final queries using a trained article-query model")
    tag_queries.add_argument("--dataset", type=Path, required=True)
    tag_queries.add_argument("--vocab", type=Path, required=True)
    tag_queries.add_argument("--model-dir", type=Path, required=True)
    tag_queries.add_argument("--output", type=Path, required=True, help="new JSON file for final query predictions")
    tag_queries.add_argument("--threshold", type=float, help="override the checkpoint's validation threshold")
    tag_queries.add_argument("--batch-size", type=_positive_int, default=16)
    tag = concepts_commands.add_parser("tag", help="export article tag indexes for the retrieval experiments")
    tag.add_argument("--dataset", type=Path, required=True)
    tag.add_argument("--vocab", type=Path, required=True)
    tag.add_argument("--pipeline", choices=CONCEPT_PIPELINES, default=ARTICLE_ONLY)
    tag.add_argument("--tagger-kind", choices=("bert",), default="bert")
    tag.add_argument("--model-dir", type=Path, required=True, help="local fine-tuned BERT tagger directory")
    tag.add_argument("--threshold", type=float, default=0.5)
    tag.add_argument("--batch-size", type=_positive_int, default=16, help="BERT inference batch size")
    tag.add_argument("--output-articles", type=Path, required=True)
    tag.add_argument("--output-queries", type=Path, help="tune_train tag map output (required for article-query)")
    return parser


def _tag_rows(tagger: ConceptTagger, rows: list[dict[str, str]], id_key: str, batch_size: int) -> dict[str, set[str]]:
    tags: dict[str, set[str]] = {}
    total = len(rows)
    for start in range(0, total, batch_size):
        batch = rows[start:start + batch_size]
        texts = [f"{row['name']}\n{row['content']}" if id_key == "article_id" else row["text"] for row in batch]
        labels = tagger.tag_batch(texts)
        tags.update((row[id_key], concepts) for row, concepts in zip(batch, labels, strict=True))
        processed = start + len(batch)
        if start == 0 or processed == total or processed // 1000 > start // 1000:
            print(f"[tag] {id_key}: {processed}/{total}", file=sys.stderr, flush=True)
    return tags


def _tag_final_queries(args: argparse.Namespace) -> None:
    if args.output.exists():
        raise ValueError(f"choose a new query prediction output file: {args.output}")
    splits = json.loads((args.dataset / "splits.json").read_text(encoding="utf-8"))
    queries = read_jsonl(args.dataset / "queries.jsonl")
    train_ids = {row["query_id"] for row in tune_train_queries(queries, splits)}
    final_ids = splits["final"]
    by_id = {row["query_id"]: row for row in queries}
    if not final_ids or len(set(final_ids)) != len(final_ids) or not set(final_ids) <= by_id.keys():
        raise ValueError("final split must contain unique, known query IDs")

    concepts = load_concept_vocab(args.vocab)
    tagger = BertTagger(concepts, args.model_dir, threshold=args.threshold, pipeline=ARTICLE_QUERY)
    if tagger.dataset_hash != args.dataset.name:
        raise ValueError("the BERT checkpoint was trained for a different dataset")
    if not tagger.training_query_ids or not set(tagger.training_query_ids) <= train_ids:
        raise ValueError("the BERT checkpoint must record training queries from tune_train only")

    final_queries = [by_id[query_id] for query_id in final_ids]
    predictions = []
    for start in range(0, len(final_queries), args.batch_size):
        batch = final_queries[start:start + args.batch_size]
        labels = tagger.predict_batch([row["text"] for row in batch])
        predictions.extend({**row, **prediction} for row, prediction in zip(batch, labels, strict=True))
    top_labels = {row["labels"][0]["concept_id"] for row in predictions}
    top_scores = [row["labels"][0]["score"] for row in predictions]
    label_sets = {frozenset(label["concept_id"] for label in row["labels"]) for row in predictions}
    if (len(predictions) >= 20 and len(top_labels) == len(label_sets) == 1
            and max(top_scores) - min(top_scores) < 0.002):
        raise ValueError("this checkpoint produces nearly identical top labels and scores; train a new BERT checkpoint")
    tags = {
        row["query_id"]: [label["concept_id"] for label in row["labels"]]
        for row in predictions
    }
    identity = tag_map_identity(ARTICLE_QUERY, args.dataset.name, "bert", tagger.threshold, tagger.model_id)
    save_tag_map(args.output, tags, identity={**identity, "kind": "queries", "split": "final"}, predictions=predictions)
    print(json.dumps({"output": str(args.output), "split": "final", "queries": len(tags),
                      "top1_fallback": sum(row["used_top1_fallback"] for row in predictions)}, ensure_ascii=False))


def _run_concepts(args: argparse.Namespace) -> None:
    if args.concepts_command == "annotate":
        run_annotation(args)
        return
    if args.concepts_command == "tag-queries":
        _tag_final_queries(args)
        return
    if args.concepts_command == "tag":
        mixed = args.pipeline == ARTICLE_QUERY
        if mixed and args.output_queries is None:
            raise ValueError("article-query tagging requires --output-queries")
        if not mixed and args.output_queries is not None:
            raise ValueError("article-only tagging exports only --output-articles")
        if args.output_queries is not None and args.output_queries.resolve() == args.output_articles.resolve():
            raise ValueError("write article and query tags to different files")
        data = load_dataset(args.dataset)
        queries = tune_train_queries(data["queries"], data["splits"]) if mixed else []
        concepts = load_concept_vocab(args.vocab)
        tagger = BertTagger(concepts, args.model_dir, threshold=args.threshold, pipeline=args.pipeline)
        identity = tag_map_identity(args.pipeline, data["dataset_hash"], args.tagger_kind, args.threshold, tagger.model_id)
        article_tags = _tag_rows(tagger, data["corpus"], "article_id", args.batch_size)
        save_tag_map(args.output_articles, article_tags, identity={**identity, "kind": "articles"})
        result = {"pipeline": args.pipeline, "article_tags": str(args.output_articles), "articles": len(article_tags)}
        if args.output_queries is not None:
            query_tags = _tag_rows(tagger, queries, "query_id", args.batch_size)
            save_tag_map(args.output_queries, query_tags, identity={**identity, "kind": "queries", "split": "tune_train"})
            result.update(query_tags=str(args.output_queries), queries=len(query_tags))
        print(json.dumps(result, ensure_ascii=False))
        return
    raise ValueError(f"unknown concepts command: {args.concepts_command}")


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "data" and args.data_command == "prepare":
            destination = prepare_stard(args.raw_root, args.output_root)
            print(json.dumps({"dataset": str(destination), "dataset_hash": destination.name}, ensure_ascii=False))
            return
        if args.command == "concepts":
            _run_concepts(args)
            return
        load_dotenv(dotenv_path=Path(".env"), encoding="utf-8-sig", override=False)
        if args.command == "acceptance":
            if len(args.query_ids) != 3:
                raise ValueError("acceptance requires exactly three fixed query ids")
            destinations = []
            runner = ExperimentRunner()
            strategies = ["baseline_hybrid", "jev_pre_route", "jev_post_rerank"]
            if args.include_cross_encoder:
                strategies.append("cross_encoder_rerank")
            for strategy in strategies:
                destinations.append(runner.run(args.dataset, RunOptions(
                    strategy=strategy, query_ids=args.query_ids, run_id=f"{args.run_prefix}-{strategy}", run_root=args.run_root,
                    legacy_jev=args.legacy_jev, candidate_k=args.candidate_k, route_threshold=args.route_threshold,
                    min_laws=args.min_laws, max_laws=args.max_laws, jev_batch_size=args.jev_batch_size,
                    pre_cost_ceiling_usd=args.pre_cost_ceiling_usd,
                    domain_initial_n=args.domain_initial_n,
                    choice_max_files=args.choice_max_files, selected_files=args.selected_files,
                    post_shortlist_n=args.post_shortlist_n, dense_backend=args.dense_backend, file_domains_path=args.file_domains,
                    navigation_model=args.navigation_model, cache_root=args.cache_root,
                )))
            print(json.dumps({"runs": [str(path) for path in destinations]}, ensure_ascii=False))
            return
        if args.pipeline is not None and args.strategy != "during_tagging":
            raise ValueError("--pipeline is only used with --strategy during_tagging")
        pipeline = args.pipeline or (ARTICLE_QUERY if args.query_tags is not None else ARTICLE_ONLY)
        run_name = f"{args.strategy}-{pipeline}" if args.strategy == "during_tagging" else args.strategy
        run_id = args.run_id or f"{run_name}-{uuid.uuid4().hex[:12]}"
        destination = ExperimentRunner().run(args.dataset, RunOptions(
            strategy=args.strategy, query_ids=args.query_ids, run_id=run_id, run_root=args.run_root,
            legacy_jev=args.legacy_jev, candidate_k=args.candidate_k, top_k=args.top_k, rrf_constant=args.rrf_constant,
            route_threshold=args.route_threshold, min_laws=args.min_laws, max_laws=args.max_laws,
            jev_batch_size=args.jev_batch_size, pre_cost_ceiling_usd=args.pre_cost_ceiling_usd,
            cache_root=args.cache_root, tag_weights=args.tag_weights,
            article_tags_path=args.article_tags, concept_vocab_path=args.concept_vocab,
            tagger_kind=args.tagger_kind, bert_model_dir=args.bert_model_dir, tag_threshold=args.tag_threshold,
            concept_pipeline=pipeline,
            article_weak_labels_path=args.article_weak_labels, query_tags_path=args.query_tags,
            domain_initial_n=args.domain_initial_n, choice_max_files=args.choice_max_files,
            selected_files=args.selected_files, post_shortlist_n=args.post_shortlist_n,
            dense_backend=args.dense_backend, file_domains_path=args.file_domains, navigation_model=args.navigation_model,
        ))
        print(json.dumps({"run": str(destination), "run_id": run_id}, ensure_ascii=False))
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
