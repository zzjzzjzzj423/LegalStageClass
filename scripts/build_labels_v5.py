"""Re-annotate the v3 corpus and tune_train with grounded, more specific labels."""

from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from legal_stage_class.concepts import normalize_vocab, save_concept_vocab, save_weak_labels
from legal_stage_class.data import load_dataset, tune_train_queries
from legal_stage_class.offline_annotation import FACETS, build_matcher, normalized, taxonomy_from_file
from legal_stage_class.util import read_jsonl, write_json


BUNDLES = ROOT / "artifacts/concept-comparison"
V3 = BUNDLES / "paired-review-v3-55348a-1235q"
V5 = BUNDLES / "grounded-v5-context-55348a-1235q"
V3_MODEL = ROOT / "artifacts/query-tagging/version-comparison-20261108-233025-511202/v3/tagger"
RULES = ROOT / "configs/legal_label_refinements_v5.txt"
STRICT = {
    "快递遗失与迟延": re.compile(r"(?:快递|快件|寄递|寄送|物流|包裹).{0,36}(?:丢失|丢了|遗失|灭失|迟延|延误|晚到|没收到|毁损)|(?:丢失|丢了|遗失|迟延|延误|没收到).{0,25}(?:快递|快件|包裹)"),
    "相邻通行与地役权": re.compile(r"地役权|通行|巷道|(?:道路|通道|过道).{0,25}(?:封|堵|使用|出入)|(?:堵|封).{0,15}(?:道路|通道|过道)"),
    "普通诈骗与扒窃": re.compile(r"诈骗|骗钱|骗保|被.{0,8}骗|假借.{0,12}骗|扒窃|掏.{0,5}口袋"),
    "药品器械与疫苗": re.compile(r"(?:药品|疫苗|医疗器械).{0,28}(?:生产|销售|经营|使用|接种|许可|检验|注册|质量|不良|假药|劣药)|(?:药品|疫苗|医疗器械).{0,14}(?:怎么|如何|能否)"),
}
SUPPLEMENT = {
    "留置与返还": re.compile(r"留置权|留置物|动产留置|留置.{0,6}(?:货物|财产|车辆|物品)|(?:保管|运输|货物).{0,28}留置"),
    "运输合同与客货运": re.compile(r"运输合同|承运人|托运人|客运合同|货运合同|运费|运送旅客"),
    "相邻用水排水": re.compile(r"相邻.{0,30}(?:用水|排水|漏水)|(?:楼上|楼下|邻居|隔壁).{0,30}(?:漏水|渗水|排水|滴水)|自然流水"),
    "噪声污染": re.compile(r"噪声|噪音|装修扰民|噪声超标|吵得.{0,12}(?:休息|睡觉)"),
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rule_rows(path):
    rows = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        name, article, query = line.split("\t")
        if not name or not article or not query or name in rows:
            raise ValueError(f"invalid refinement at {path}:{number}")
        rows[name] = re.compile(article), re.compile(query)
    return rows


def pair_stats(qtags, atags, refs):
    counts = Counter(len(qtags[qid] & atags[aid]) for qid, aids in refs.items() for aid in aids)
    return {"pairs":sum(counts.values()),"no_shared_label":counts[0],"shared_label_histogram":dict(sorted(counts.items()))}


def build(output: Path, rules_path: Path, *, keep_context: bool = False):
    if output.exists():
        raise ValueError(f"choose a new label output directory: {output}")
    source = read_json(V3 / "concept_vocab.json")
    names = {row["concept_id"]:row["name"] for row in source["concepts"]}
    descriptions = {row["name"]:row["description"] for row in source["concepts"]}
    fine_names = {names[cid] for cid, kind in source["kinds"].items() if kind == "detail"}
    dataset_hash = source["source"]["dataset_hash"]
    data = load_dataset(ROOT/"data/processed/stard"/dataset_hash)
    queries = tune_train_queries(data["queries"], data["splits"])
    model_meta = read_json(V3_MODEL/"concept_labels.json")
    train = set(model_meta["training_query_ids"])
    heldout = {q["query_id"] for q in queries} - train
    if model_meta["dataset_hash"] != dataset_hash or len(train) != 1112 or len(heldout) != 123:
        raise ValueError("v5 annotation needs the original v3 train/validation split")
    refs = {qid:set() for qid in train}
    for row in data["qrels"]:
        if row["query_id"] in refs and row["relevance"] > 0:
            refs[row["query_id"]].add(row["article_id"])
    if any(not row for row in refs.values()):
        raise ValueError("every training query must have relevant articles")
    old_articles = {row["article_id"]:{names[c] for c in row["concepts"]}
                    for row in read_jsonl(V3/"article-only/weak_labels.jsonl")}
    old_queries = {row["query_id"]:{names[c] for c in row["concepts"]}
                   for row in read_jsonl(V3/"article-query/weak_labels.jsonl") if "query_id" in row}
    lexicon = taxonomy_from_file(ROOT/"configs/legal_concept_taxonomy_v2.txt")
    literal = build_matcher(lexicon)
    extra = defaultdict(list)
    vetted_articles = defaultdict(set)
    for version in ("paired-review", "paired-review-v2", "paired-review-v3"):
        review = read_json(BUNDLES/f"{version}-55348a-1235q"/"pair_review.json")
        if review["dataset_hash"] != dataset_hash:
            raise ValueError("v3 review lineage belongs to another dataset")
        for key in ("existing_concept_rules","new_concepts"):
            for row in review.get(key, []):
                if row["label"] in fine_names:
                    extra[row["label"]].append(re.compile(row["pattern"]))
        for row in review.get("reviewed_corrections", []):
            label = row.get("shared_label")
            if row.get("query_id") in train and label in fine_names:
                vetted_articles[row["article_id"]].add(label)
    rules = rule_rows(rules_path)
    if rules.keys() & descriptions.keys():
        raise ValueError("new refinement names must not duplicate an existing label")
    facets = {name:re.compile(pattern) for name,pattern in FACETS.items()}
    law_name = {row["law_id"]:row["canonical_law_name"] for row in data["laws"]}
    article_facets, query_facets = {}, {}
    atags, qtags = {}, {}
    removed, added = Counter(), Counter()

    def annotate(text, previous, mode, vetted=()):
        body = normalized(text)
        aliases = literal(body) & fine_names
        grounded = aliases | {label for label, patterns in extra.items() if any(p.search(body) for p in patterns)}
        labels = previous & fine_names
        if mode == 0:
            labels &= grounded | set(vetted)
        else:
            labels |= grounded
        labels.update(label for label, p in SUPPLEMENT.items() if label in fine_names and p.search(body))
        labels.difference_update({label for label, p in STRICT.items() if label in labels and not p.search(body)})
        labels.update(label for label, patterns in rules.items() if patterns[mode].search(body))
        if keep_context:
            labels.update(label for label in previous if label.startswith(("主题：", "条文功能：")))
        # Keep legal function cues for supported compound labels only.
        cues = {label for label, p in facets.items() if p.search(body)}
        return labels, cues

    for row in data["corpus"]:
        aid = row["article_id"]
        labels, cues = annotate(row["content"],old_articles[aid],0,vetted_articles[aid])
        article_facets[aid] = cues
        if not labels:
            labels = {f"法规：{law_name[row['law_id']]}"}
        atags[aid] = labels
        removed["articles"] += len(old_articles[aid]-labels)
        added["articles"] += len(labels-old_articles[aid])
    for row in queries:
        qid = row["query_id"]
        labels, cues = annotate(row["text"],old_queries[qid],1)
        query_facets[qid] = cues
        if not labels:
            # A previously reviewed fine annotation is preferable to an empty target.
            labels = old_queries[qid] & fine_names
        if not labels:
            raise ValueError(f"query {qid} has no substantive label")
        qtags[qid] = labels
        removed["queries"] += len(old_queries[qid]-labels)
        added["queries"] += len(labels-old_queries[qid])

    # Admit a compound label only when its constituent concepts describe both
    # sides of multiple known training pairs and its article posting list is selective.
    support = Counter()
    for qid, articles in refs.items():
        supported = set()
        for aid in articles:
            shared = qtags[qid] & atags[aid]
            supported.update(("detail",a,b) for a,b in itertools.combinations(sorted(shared & fine_names),2))
            supported.update(("function",a,b) for a in shared & fine_names for b in query_facets[qid]&article_facets[aid])
        support.update(supported)
    postings = defaultdict(set)
    for aid, labels in atags.items():
        for tag in labels:
            postings["label",tag].add(aid)
        for facet in article_facets[aid]:
            postings["function",facet].add(aid)
    compounds = []
    for (kind,a,b), n in support.items():
        if n < 3:
            continue
        article_ids = postings["label",a] & postings["label" if kind=="detail" else "function",b]
        if not 2 <= len(article_ids) <= 120:
            continue
        query_ids = {qid for qid, labels in qtags.items() if a in labels and b in (labels if kind=="detail" else query_facets[qid])}
        if n < 0.45 * len(query_ids & train):
            continue
        compounds.append((n,len(article_ids),kind,a,b,article_ids,query_ids))
    compounds.sort(key=lambda row:(-row[0],row[1],row[2],row[3],row[4]))
    kept = []
    for support_count,df,kind,a,b,article_ids,query_ids in compounds[:70]:
        name = f"{a} · {b}"
        for aid in article_ids:
            atags[aid].add(name)
        for qid in query_ids:
            qtags[qid].add(name)
        descriptions[name] = f"同时涉及「{a}」和「{b}」的具体法律问题。"
        kept.append({"name":name,"train_pair_queries":support_count,"articles":df,"tune_train_queries":len(query_ids)})

    article_frequency = Counter(label for labels in atags.values() for label in labels)
    query_frequency = Counter(label for labels in qtags.values() for label in labels)
    all_labels = article_frequency.keys() | query_frequency.keys()
    vocab = normalize_vocab([{"name":label,"description":descriptions.get(label,f"与「{label}」相关的具体法律要件、事实或法律后果。")}
                             for label in sorted(all_labels)])
    label_ids = {row["name"]:row["concept_id"] for row in vocab}
    kinds = {cid:("scope" if name.startswith("法规：") else "compound" if " · " in name else
                  "topic" if name.startswith("主题：") else "facet" if name.startswith("条文功能：") else "detail")
             for name,cid in label_ids.items()}
    articles = [{"article_id":row["article_id"],"text":f"{row['name']}\n{row['content']}",
                 "concepts":sorted(label_ids[label] for label in atags[row["article_id"]])} for row in data["corpus"]]
    query_rows = [{**q,"concepts":sorted(label_ids[label] for label in qtags[q["query_id"]])} for q in queries]
    output.mkdir(parents=True,exist_ok=False)
    save_concept_vocab(output/"concept_vocab.json",vocab,extra={"kinds":kinds,"source":{
        "dataset_hash":dataset_hash,"method":"v5_body_grounded_refinements","parent_bundle":V3.name,
        "pair_supervision":"train_only_compound_label_selection","keeps_v3_context":keep_context}})
    save_weak_labels(output/"article-only/weak_labels.jsonl",articles)
    save_weak_labels(output/"article-query/weak_labels.jsonl",articles+query_rows)
    summary = {"version":5,"keeps_v3_context":keep_context,"articles":len(articles),"tune_train":len(query_rows),"training_queries":len(train),
               "heldout_queries":len(heldout),"final_queries_annotated":0,"vocabulary":dict(Counter(kinds.values())),
               "articles_scope_only":sum(all(label.startswith("法规：") for label in tags) for tags in atags.values()),
               "article_label_counts":dict(sorted(Counter(map(len,atags.values())).items())),
               "query_label_counts":dict(sorted(Counter(map(len,qtags.values())).items())),
               "removed_legacy_assignments":dict(removed),"added_base_assignments":dict(added),
               "new_curated_rules":[{"name":name,"articles":article_frequency[name],"tune_train_queries":query_frequency[name]} for name in rules],
               "new_compounds":kept,
               "old_train_pair_overlap":pair_stats(old_queries,old_articles,refs),
               "new_train_pair_overlap":pair_stats(qtags,atags,refs)}
    write_json(output/"annotation_summary.json",summary)
    print(json.dumps({k:v for k,v in summary.items() if k not in {"new_curated_rules","new_compounds"}},ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=V5)
    parser.add_argument("--rules",type=Path,default=RULES)
    parser.add_argument("--keep-context",action=argparse.BooleanOptionalAction,default=True,
                        help="retain v3 topic/function labels for broad coverage")
    args = parser.parse_args()
    build(args.output,args.rules,keep_context=args.keep_context)


if __name__ == "__main__":
    main()
