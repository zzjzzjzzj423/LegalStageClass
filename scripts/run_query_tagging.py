"""Train BERT, label final STARD queries, or evaluate final article retrieval."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LABELS = ROOT / "artifacts/concept-comparison/expanded-offline-55348a-1235q"
V5_LABELS = ROOT / "artifacts/concept-comparison/grounded-v5-context-55348a-1235q"
RUNS_ROOT = ROOT / "artifacts/query-tagging"
V5_PARENT = RUNS_ROOT / "version-comparison-20261108-233025-511202/v3/tagger"


def latest_checkpoint(dataset_hash: str, concept_ids: list[str]) -> Path:
    candidates: list[tuple[int, Path]] = []
    for metadata_path in RUNS_ROOT.glob("bert-*/tagger/concept_labels.json"):
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            completed_at = metadata_path.stat().st_mtime_ns
        except (OSError, ValueError):
            continue
        model_dir = metadata_path.parent
        if (
            isinstance(metadata, dict)
            and metadata.get("pipeline") == "article-query"
            and metadata.get("dataset_hash") == dataset_hash
            and metadata.get("concept_ids") == concept_ids
            and (model_dir / "config.json").is_file()
            and ((model_dir / "model.safetensors").is_file() or (model_dir / "pytorch_model.bin").is_file())
        ):
            candidates.append((completed_at, model_dir))
    if candidates:
        return max(candidates)[1]
    raise ValueError("no compatible trained BERT found; run with --train-only or --train-refined, or provide --model-dir")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS, help="directory with the vocabulary and mixed labels")
    parser.add_argument("--dataset", type=Path, help="processed dataset (default: dataset recorded in the vocabulary)")
    parser.add_argument("--output-dir", type=Path, help="new directory for the checkpoint and predictions")
    parser.add_argument("--model", default="bert-base-chinese", help="cached base model name or local model path")
    parser.add_argument("--model-dir", type=Path,
                        help="existing checkpoint for inference or first-stage checkpoint for --train-refined")
    parser.add_argument("--query-tags", type=Path, help="reuse an existing final_query_tags.json with --evaluate-final")
    version = parser.add_mutually_exclusive_group()
    version.add_argument("--improved-labels", action="store_true", help="use the validated v4 label route with --evaluate-final")
    version.add_argument("--label-v5", action="store_true", help="use the v5 label bundle with the original TagOverlap scoring")
    version.add_argument("--label-v6", action="store_true", help="use the v6 label route with training-query label overlap")
    version.add_argument("--label-v7", action="store_true", help="use the final v7 label route with up to 75 similar training queries")
    version.add_argument("--label-v8", action="store_true",
                         help="run BERT tag retrieval inside the shared BGE-M3 directory")
    parser.add_argument("--tag-weights", help="comma-separated BM25,Dense,Label RRF weights for --evaluate-final")
    parser.add_argument("--v8-params", help="v8 label parameters K,D,B (neighbors,direct cap,reference bonus)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--train-only", action="store_true", help="train and save the model")
    mode.add_argument("--train-refined", action="store_true",
                      help="train the first-stage BERT, then fine-tune it on queries and a sample of articles")
    mode.add_argument("--final-only", action="store_true", help="label final queries with the latest compatible model")
    mode.add_argument("--evaluate-final", action="store_true", help="evaluate article retrieval on all final queries")
    parser.add_argument("--epochs", type=float, default=1.0, help="first-stage training epochs")
    parser.add_argument("--batch-size", type=int, help="training batch size (default: 24 for --train-refined, otherwise 8)")
    parser.add_argument("--eval-split", type=float, default=0.1, help="fraction of tune_train queries held out for validation")
    parser.add_argument("--threshold", type=float, help="override the checkpoint's validation threshold")
    args = parser.parse_args()
    if args.v8_params is not None and not (args.evaluate_final and args.label_v8):
        parser.error("--v8-params requires --evaluate-final --label-v8")
    if args.label_v5:
        if args.labels != DEFAULT_LABELS:
            parser.error("--label-v5 selects its own label bundle; omit --labels")
        args.labels = V5_LABELS
    uses_cached_label_route = args.improved_labels or args.label_v6 or args.label_v7 or args.label_v8
    if (uses_cached_label_route or args.tag_weights is not None) and not args.evaluate_final:
        parser.error("--improved-labels, --label-v6, --label-v7, --label-v8 and --tag-weights require --evaluate-final")
    if uses_cached_label_route:
        if args.labels != DEFAULT_LABELS or any(x is not None for x in (
            args.dataset, args.model_dir, args.query_tags, args.threshold, args.batch_size,
        )):
            parser.error("v4, v6, v7 and v8 use the validated v3 checkpoint, labels and split; omit input overrides")
        route = "v8" if args.label_v8 else "v7" if args.label_v7 else "v6" if args.label_v6 else "v4"
        run_dir = (args.output_dir or RUNS_ROOT / f"eval-{route}-{datetime.now():%Y%m%d-%H%M%S-%f}").resolve()
        script = f"run_tag_retrieval_{route}.py" if route in {"v7", "v8"} else "run_tag_retrieval_v4.py"
        command = [
            sys.executable, str(ROOT / "scripts" / script), "--output", str(run_dir),
        ]
        if not args.label_v8:
            command.append("--evaluate-final")
        if route in {"v4", "v6"}:
            command.extend(("--selection", str(RUNS_ROOT / "v4-label-retrieval/validation.json")))
        if args.label_v6:
            command.extend(("--query-similarity", "label-overlap"))
        if args.tag_weights is not None:
            command.extend(("--tag-weights", args.tag_weights))
        if args.v8_params is not None:
            command.extend(("--label-params", args.v8_params))
        result = subprocess.run(command, cwd=ROOT)
        if result.returncode:
            parser.exit(result.returncode, f"Workflow stopped. Output directory: {run_dir}\n")
        return
    if args.threshold is not None and not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")
    if args.train_only and args.model_dir is not None:
        parser.error("--model-dir requires inference or --train-refined")
    if args.query_tags is not None and (not args.evaluate_final or args.model_dir is not None):
        parser.error("--query-tags requires --evaluate-final and selects the model through the saved predictions")

    vocab = args.labels.resolve() / "concept_vocab.json"
    weak_labels = vocab.parent / "article-query" / "weak_labels.jsonl"
    article_weak_labels = vocab.parent / "article-only" / "weak_labels.jsonl"
    saved_predictions = args.query_tags.resolve() if args.query_tags is not None else None
    model_dir = args.model_dir.resolve() if args.model_dir is not None else None
    training_only = args.train_only or args.train_refined
    try:
        if not vocab.is_file():
            raise ValueError(f"concept vocabulary not found: {vocab}")
        vocab_data = json.loads(vocab.read_text(encoding="utf-8"))
        if args.dataset is None:
            dataset_hash = vocab_data.get("source", {}).get("dataset_hash")
            if not isinstance(dataset_hash, str) or dataset_hash in {"", ".", ".."} or Path(dataset_hash).name != dataset_hash:
                raise ValueError("provide --dataset when the vocabulary has no valid dataset hash")
            dataset = ROOT / "data/processed/stard" / dataset_hash
        else:
            dataset = args.dataset.resolve()
        if not (dataset / "queries.jsonl").is_file():
            raise ValueError(f"query data not found in {dataset}")
        final_ids = json.loads((dataset / "splits.json").read_text(encoding="utf-8")).get("final", [])
        if not training_only and not final_ids:
            raise ValueError("the dataset must have a nonempty final split")
        if args.evaluate_final and not article_weak_labels.is_file():
            raise ValueError(f"article weak labels not found: {article_weak_labels}")
        if saved_predictions is not None and not saved_predictions.is_file():
            raise ValueError(f"final query predictions not found: {saved_predictions}")
        if (args.final_only or args.evaluate_final) and model_dir is None and saved_predictions is None:
            concept_ids = sorted(concept["concept_id"] for concept in vocab_data["concepts"])
            model_dir = latest_checkpoint(dataset.name, concept_ids)
        train_base = model_dir is None and saved_predictions is None
        if (train_base or args.train_refined) and not weak_labels.is_file():
            raise ValueError(f"mixed training labels not found: {weak_labels}")
        if model_dir is not None and not (model_dir / "concept_labels.json").is_file():
            raise ValueError(f"trained model metadata not found in {model_dir}")
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        prefix = "eval" if args.evaluate_final else "final" if args.final_only else "bert"
        run_dir = (args.output_dir or RUNS_ROOT / f"{prefix}-{timestamp}").resolve()
        run_dir.mkdir(parents=True, exist_ok=False)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    env = os.environ.copy()
    source_paths = [str(ROOT / "src"), str(ROOT)]
    if env.get("PYTHONPATH"):
        source_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(source_paths)
    env["HF_HUB_OFFLINE"] = "1"

    predictions = saved_predictions or run_dir / "final_query_tags.json"
    shared_args = ["--dataset", str(dataset), "--vocab", str(vocab)]
    batch_size = args.batch_size if args.batch_size is not None else (24 if args.train_refined else 8)
    train_args = [
        sys.executable, str(ROOT / "scripts/train_tagger.py"), *shared_args,
        "--weak-labels", str(weak_labels), "--batch-size", str(batch_size),
    ]
    print(f"[workflow] Output directory: {run_dir}", flush=True)
    try:
        if args.label_v5 and args.train_refined and model_dir is None:
            model_dir = run_dir / "label-init"
            subprocess.run([
                sys.executable, str(ROOT / "scripts/prepare_v5_checkpoint.py"),
                "--source", str(V5_PARENT), "--vocab", str(vocab), "--output", str(model_dir),
            ], cwd=ROOT, env=env, check=True)
            train_base = False
        if train_base:
            model_dir = run_dir / ("base-tagger" if args.train_refined else "tagger")
            print("[workflow] Training BERT on the article and tune_train labels", flush=True)
            subprocess.run([
                *train_args, "--output", str(model_dir), "--model", args.model,
                "--epochs", str(args.epochs), "--eval-split", str(args.eval_split),
            ], env=env, check=True)
        if args.train_refined:
            print(f"[workflow] Fine-tuning BERT from {model_dir} for 3 more epochs", flush=True)
            refined_dir = run_dir / "tagger"
            subprocess.run([
                *train_args, "--output", str(refined_dir), "--refine-from", str(model_dir),
                "--epochs", "3", "--learning-rate", "1e-5",
            ], env=env, check=True)
            model_dir = refined_dir
        if training_only:
            print(f"[workflow] Saved BERT to {model_dir}")
            return
        if saved_predictions is None:
            print(f"[workflow] Predicting labels for final queries with {model_dir}", flush=True)
            prediction_args = [
                sys.executable, "-m", "legal_stage_class", "concepts", "tag-queries", *shared_args,
                "--model-dir", str(model_dir), "--output", str(predictions),
            ]
            if args.threshold is not None:
                prediction_args.extend(("--threshold", str(args.threshold)))
            subprocess.run(prediction_args, env=env, check=True)
            print(f"[workflow] Saved query predictions to {predictions}", flush=True)
        if args.evaluate_final and args.label_v5:
            print(f"[workflow] Evaluating v5 on {len(final_ids)} final queries with unchanged TagOverlap and RRF", flush=True)
            command = [sys.executable, str(ROOT / "scripts/evaluate_labels_v5.py"),
                       "--dataset", str(dataset), "--vocab", str(vocab), "--predictions", str(predictions),
                       "--output", str(run_dir / "retrieval")]
            if args.tag_weights is not None:
                command.extend(("--tag-weights", args.tag_weights))
            subprocess.run(command, cwd=ROOT, env=env, check=True)
            print(f"[workflow] Saved retrieval metrics to {run_dir / 'retrieval' / 'metrics.json'}")
        elif args.evaluate_final:
            print(f"[workflow] Evaluating article retrieval for {len(final_ids)} final queries", flush=True)
            retrieval_args = [
                sys.executable, "-m", "legal_stage_class", "run", "--strategy", "during_tagging",
                "--dataset", str(dataset), "--query-ids", ",".join(final_ids), "--concept-vocab", str(vocab),
                "--article-weak-labels", str(article_weak_labels), "--query-tags", str(predictions),
                "--run-root", str(run_dir), "--run-id", "retrieval",
                "--cache-root", str(ROOT / ".cache/legal-stage-class"),
            ]
            if args.tag_weights is not None:
                retrieval_args.extend(("--tag-weights", args.tag_weights))
            subprocess.run(retrieval_args, env=env, check=True)
            print(f"[workflow] Saved retrieval metrics to {run_dir / 'retrieval' / 'metrics.json'}")
    except subprocess.CalledProcessError as exc:
        parser.exit(exc.returncode, f"Workflow stopped. Output directory: {run_dir}\n")


if __name__ == "__main__":
    main()
