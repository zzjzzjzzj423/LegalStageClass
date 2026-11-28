"""Build the expanded STARD vocabulary and label both concept training arms offline."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import uuid
from collections import Counter, defaultdict
from pathlib import Path

from .concepts import (
    ARTICLE_ONLY, ARTICLE_QUERY, normalize_vocab, save_concept_vocab, save_weak_labels,
)
from .data import load_dataset, tune_train_queries
from .util import write_json


DEFAULT_TAXONOMY = Path("configs/legal_concept_taxonomy_v2.txt")
DEFAULT_QUERY_REVIEW = Path("configs/stard_tune_train_label_review_v2.json")


FACETS = {
    "适用范围与定义": r"适用于|适用范围|本.{0,5}所称|本.{0,5}所指|是指|统称|以下简称|定义为|什么是|如何认定|属于什么",
    "生效废止与衔接": r"(公布|发布|印发)之日起(施行|实施)|自.{0,24}(起|之日)(施行|实施|生效)|同时废止|施行前|施行后|过渡期",
    "权限与职责分工": r"负责.{0,18}(工作|管理|监督|组织|实施)|主管部门负责|职权范围|职责分工|法定职责|监管职责|由.{1,10}(统一领导|组织实施)",
    "申请条件与资格": r"申请.{0,20}(应当符合|具备|需要哪些条件)|应当具备下列|符合下列条件|申请条件|有哪些条件|需要哪些条件|满足什么条件",
    "申报审批与材料": r"提出申请|申请书|申请材料|提交.{0,12}(材料|证明)|办理程序|审批程序|审核程序|如何办理|如何申请|怎么申请|如何设立|怎么设立",
    "权利与义务": r"享有.{0,12}权利|履行.{0,12}义务|承担.{0,8}义务|下列义务|义务包括|哪些权利|权利有哪些|不得拒绝",
    "禁止行为与例外": r"禁止.{0,12}|不得.{0,12}|除外|另有规定|未经.{0,12}不得|例外情形",
    "期限与时间节点": r"期限|届满|起算|有效期|[零一二三四五六七八九十百0-9]+(个工作日|小时|日内|月内|年内)|何时|什么时候|多久|到期",
    "费用与支付结算": r"费用|金额|报酬|价款|收费|退款|缴纳|支付|退还|利息|本金|结算|交费|补交|返还押金",
    "法律后果与责任": r"赔偿|补偿|法律后果|追究.{0,6}责任|承担.{0,8}责任|应当承担|如何承担|谁承担|法律责任|依法处罚|负.{0,8}责任|免责",
    "救济与争议处理": r"救济|申请复议|提起.{0,6}诉讼|申请仲裁|投诉|举报|提出异议|争议.{0,8}处理|提出申诉",
    "变更终止与撤销": r"变更|终止|解除|撤销|注销|撤回|废止",
    "监督检查与整改": r"监督检查|监督管理|检查结果|责令.{0,8}(改正|整改)|现场检查|日常监管|执法检查",
    "技术规范与标准": r"技术标准|技术规范|国家标准|行业标准|标准要求|操作规程|技术规程|符合.{0,10}标准|安全规范",
}


def normalized(text):
    return re.sub(r"\s+|\\[nr]", "", text)


def taxonomy_from_file(path):
    entries = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        group, name, alias_text = (part.strip() for part in line.split("|"))
        aliases = set(alias_text.split("/"))
        if name in entries or any(len(alias) < 2 for alias in aliases):
            raise ValueError(f"invalid or duplicate concept: {name}")
        entries[name] = (group, aliases)
    return entries


def build_matcher(entries):
    prefixes = defaultdict(list)
    for name, (_, aliases) in entries.items():
        for alias in sorted(aliases):
            prefixes[alias[:2]].append((alias, name))

    def match(text):
        seen = set()
        for i in range(len(text) - 1):
            for alias, name in prefixes.get(text[i:i + 2], ()):
                if name not in seen and text.startswith(alias, i):
                    seen.add(name)
        return seen

    return match


def add_annotation_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--taxonomy", type=Path, default=DEFAULT_TAXONOMY, help="Local taxonomy (default: %(default)s)")
    parser.add_argument("--query-review", type=Path, help="Extra tune_train labels; use the bundled review when the dataset matches")
    parser.add_argument("--output", type=Path, help="New directory for the vocabulary and both training datasets")
    parser.add_argument("--preview-queries", action="store_true", help="List tune_train queries still missing a fine concept")


def run_annotation(args: argparse.Namespace) -> None:
    if not args.preview_queries and args.output is None:
        raise ValueError("provide --output or --preview-queries")
    if not args.preview_queries and args.output.exists():
        raise ValueError(f"choose a new annotation output directory: {args.output}")
    data = load_dataset(args.dataset)
    entries = taxonomy_from_file(args.taxonomy)
    match = build_matcher(entries)
    queries = tune_train_queries(data["queries"], data["splits"])
    query_by_id = {q["query_id"]: q for q in queries}
    additions = {}
    review_path = args.query_review or DEFAULT_QUERY_REVIEW
    if args.query_review is not None or (args.taxonomy == DEFAULT_TAXONOMY and review_path.is_file()):
        review = json.loads(review_path.read_text(encoding="utf-8"))
        if review["dataset_hash"] == data["dataset_hash"]:
            additions = review["labels"]
        elif args.query_review is not None:
            raise ValueError("the query review belongs to a different dataset")
    if not additions.keys() <= query_by_id.keys():
        raise ValueError("reviewed IDs must belong to tune_train")
    for names in additions.values():
        if not set(names) <= entries.keys():
            raise ValueError(f"unknown concept in query review: {names}")

    laws = {law["law_id"]: law["canonical_law_name"] for law in data["laws"]}
    law_entries = {
        normalized(title): ("", {normalized(title), normalized(title).removeprefix("中华人民共和国")})
        for title in laws.values()
    }
    # A raw short law name must not match a generic substring of another word.
    law_entries = {key: (group, {a for a in aliases if len(a) >= 4}) for key, (group, aliases) in law_entries.items()}
    explicit_law_mentions = build_matcher(law_entries)
    normalized_titles = {normalized(title): title for title in laws.values()}
    facet_rules = [(name, re.compile(pattern)) for name, pattern in FACETS.items()]

    def label(text, detail, scope):
        tags = detail | {f"主题：{entries[name][0]}" for name in detail} | scope
        tags.update(f"条文功能：{name}" for name, regex in facet_rules if regex.search(text))
        return tags

    q_details = {q["query_id"]: match(normalized(q["text"])) | set(additions.get(q["query_id"], [])) for q in queries}
    if args.preview_queries:
        for q in queries:
            detail = q_details[q["query_id"]]
            if not detail:
                print(f"{q['query_id']}\t{q['text']}")
        print(f"fine concepts: {len(entries)}; unmatched tune_train queries: {sum(not s for s in q_details.values())}")
        return
    if any(not detail for detail in q_details.values()):
        raise ValueError("review tune_train queries with no fine concept before generating the full export")

    records = []
    kinds = {}

    def register(name, description, kind):
        records.append({"name": name, "description": description})
        kinds[name] = kind

    for name, (group, aliases) in entries.items():
        register(name, f"{group}领域中与{name}有关的问题或规范，常见表述：{'、'.join(sorted(aliases))}。", "detail")
    for group in sorted({group for group, _ in entries.values()}):
        register(f"主题：{group}", f"涉及{group}领域下的具体制度或问题。", "topic")
    for name in FACETS:
        register(f"条文功能：{name}", f"条文或咨询关注{name}这一规范功能。", "facet")
    for title in laws.values():
        register(f"法规：{title}", f"{title}所属法规主题；用于标记该法规的条文及明确提到该法规的咨询。", "scope")

    concepts = normalize_vocab(records)
    ids = {c["name"]: c["concept_id"] for c in concepts}
    counts = {key: Counter() for key in ("articles", "tune_train")}
    stats = {key: Counter() for key in ("articles", "tune_train")}

    def emit(key, row_id, text, tags, split):
        labels = sorted(ids[name] for name in tags)
        if not labels:
            raise ValueError(f"no label for {key}={row_id}")
        stats[split][len(labels)] += 1
        counts[split].update(tags)
        return {key: row_id, "text": text, "concepts": labels}

    title_details = {law_id: match(normalized(title)) for law_id, title in laws.items()}
    articles = []
    for row in data["corpus"]:
        body = normalized(row["content"])
        details = match(body) | title_details[row["law_id"]]
        tags = label(body, details, {f"法规：{laws[row['law_id']]}"})
        articles.append(emit("article_id", row["article_id"], f"{row['name']}\n{row['content']}", tags, "articles"))
    query_rows = []
    review_rows = []
    for row in queries:
        body = normalized(row["text"])
        detail = q_details[row["query_id"]]
        # A topic contributes to both arms even if a very rare fine concept has no law occurrence.
        tags = label(body, detail, {f"法规：{normalized_titles[key]}" for key in explicit_law_mentions(body)})
        query_rows.append(emit("query_id", row["query_id"], row["text"], tags, "tune_train"))
        review_rows.append({
            "query_id": row["query_id"], "text": row["text"], "labels": sorted(tags),
            "manually_added": additions.get(row["query_id"], []),
        })

    # Omit unused draft concepts, and use identical article rows in both arms.
    used = counts["articles"].keys() | counts["tune_train"].keys()
    concepts = [c for c in concepts if c["name"] in used]
    coverage = {
        "vocabulary": dict(sorted(Counter(kinds[name] for name in used).items())),
        "shared_labels": dict(sorted(Counter(
            kinds[name] for name in counts["articles"].keys() & counts["tune_train"].keys()
        ).items())),
        "articles": {"rows": len(articles), "label_count_histogram": dict(sorted(stats["articles"].items()))},
        "tune_train": {"rows": len(query_rows), "label_count_histogram": dict(sorted(stats["tune_train"].items())),
                       "manually_supplemented": len(additions)},
        "final_queries_labelled": 0,
    }
    root = args.output.resolve()
    staging = root.parent / f".annotation-{uuid.uuid4().hex}.tmp"
    staging.mkdir(parents=True)
    try:
        save_concept_vocab(staging / "concept_vocab.json", concepts, extra={
            "source": {"method": "expanded_offline_taxonomy", "dataset_hash": data["dataset_hash"]},
            "kinds": {ids[name]: kinds[name] for name in sorted(used)},
        })
        save_weak_labels(staging / ARTICLE_ONLY / "weak_labels.jsonl", articles)
        save_weak_labels(staging / ARTICLE_QUERY / "weak_labels.jsonl", articles + query_rows)
        write_json(staging / "tune_train_review.json", review_rows)
        write_json(staging / "annotation_summary.json", coverage)
        staging.rename(root)
    finally:
        if staging.is_dir() and staging.resolve() == staging:
            shutil.rmtree(staging)
    print(json.dumps({"output": str(root), **coverage}, ensure_ascii=False))
