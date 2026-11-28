"""Create full-corpus weak labels from local Chinese concept rules."""

from __future__ import annotations

import argparse
import re
import shutil
from collections import Counter
from pathlib import Path

from legal_stage_class.concepts import (
    ARTICLE_ONLY, ARTICLE_QUERY, load_concept_vocab, load_weak_labels, save_weak_labels,
)
from legal_stage_class.data import load_dataset, tune_train_queries
from legal_stage_class.util import write_json


# Include specific phrases and colloquial query terms. A miss stays unlabelled.
RULES = {
    "主体登记": r"市场主体登记|企业登记|公司登记|个体工商户|合作社登记|工商登记|营业执照|登记机关.{0,14}(注销|撤销|注册)登记|企业名称|合伙企业|公司章程|法定代表人|股东(会|出资|资格|名册)|法人登记",
    "公告公示": r"向社会(公开|公示|公布)|信息公示|依法公示|予以公示|招领公告|公示期|发布公告|公告送达|政务公开|政府信息公开|公开征求意见|公告期满|公告之日|提前.{0,6}公告",
    "破产清理": r"破产|债权人会议|重整计划|清算组|清算报告|公司清算|债权申报|行政清理|资不抵债|清算义务人",
    "行政许可": r"行政许可|许可(证|申请|审批|事项)|许可机关|未经许可|执业资格|经营资质|资质证书|准入条件|办学资格|特许经营|许可证件|吊销.{0,5}执照|资质认定|取得资质|申请.{0,10}(许可|资质|执照)",
    "行政处罚": r"行政处罚|治安处罚|治安管理处罚|行政拘留|处以?罚款|处[零一二三四五六七八九十百千万亿0-9].{0,24}罚款|并处.{0,18}罚款|没收违法所得|吊销.{0,8}(证|执照)|责令(停产|停业|关闭|停止经营)|给予警告|罚款.{0,12}(元|以下|以上)|处罚决定|罚没",
    "行政监管": r"监督管理|监督检查|行政监管|监管职责|监管部门|监管机构|主管部门.{0,16}(监督|检查|查处)|行政执法|监管措施|行政强制|履行.{0,4}监管|分级管理|依法查处|执法监督",
    "生产经营安全": r"生产安全|安全生产|特种设备|生产经营单位.{0,14}安全|消防安全|消防法|火灾隐患|事故隐患|安全事故|安全监管|安全技术规范|安全检查|安全风险|安全设施|电梯.{0,12}(维保|维护|保养)|旅游安全|施工安全|运输安全|矿山安全|船舶安全|海上交通安全|航空安全|危险化学品|燃气安全",
    "食药安全": r"食品安全|药品管理|医疗器械|动物防疫|饲料添加剂|禁止在饲料|食品添加剂|不合格食品|食品经营|药品.{0,8}(质量|生产|经营|销售)|兽药|食品生产|假药|劣药|瘦肉精|药品安全|疫苗管理|农产品质量安全|过期食品|食品中毒",
    "刑事责任": r"刑事诉讼|刑事案件|有期徒刑|拘役|无期徒刑|死刑|共同犯罪|犯罪构成|构成.{0,10}罪的?|涉嫌.{0,10}犯罪|定罪|量刑|刑罚|被判刑|判.{0,6}年|缓刑|假释|刑罚执行|罪犯|犯罪嫌疑人|移送起诉|起诉书|非法经营罪|诈骗罪|电信诈骗|掩饰.{0,6}犯罪所得|盗刷|取保候审|属于.{0,8}共犯|刑事责任|《刑法》|中华人民共和国刑法",
    "财务会计": r"会计(制度|准则|报告|核算|报表|账簿|凭证|人员|档案)|财务(会计|报告|报表|情况说明书)|资产负债表|损益表|利润表|注册会计师|财务审计|会计法|财务造假|会计师事务所|账务处理",
    "物权与占有": r"不动产|所有权|物权|共有部分|共有财产|业主共有|业主大会|业主委员会|区分所有|物业管理|宅基地|承包经营权|土地使用权|相邻(关系|权利人)|地役权|道路通行|通行.{0,10}(费用|补偿)|占有保护|无权占有|遗失物|拾得人|返还原物|返还财产|建筑区划|房产证|产权登记|交付房屋",
    "税费管理": r"纳税|缴税|交税|税费|征税|计税|免税|减税|退税|税收|税务|所得税|增值税|营业税|关税|印花税|契税|应纳税额|行政事业性收费|监管费|规费|发票管理|逃税|税额|征收管理",
    "信息系统": r"信息系统|信息网络|数据交换|数据共享|信息共享|数据库|联网管理|档案管理|电子档案|信息平台|数据安全|网络安全|个人信息保护|电子数据|电子政务|政府网站|政务平台",
    "行政争议": r"行政诉讼|行政复议|行政争议|行政赔偿|复议机关|复议决定|复议申请|行政诉讼被告|行政行为.{0,8}(起诉|不服)|撤销.{0,7}行政行为|提起行政|行政机关.{0,8}为被告",
    "施行规则": r"(自.{0,32}(起|之日)|发布之日|公布之日)(施行|实施|生效)|同时废止|本(法|条例|规定|办法|规则|细则).{0,12}(施行前|施行后|停止执行)|诉讼时效|期间计算|计算期间|期间的计算|溯及力|溯及既往|新旧规定",
    "知识产权": r"知识产权|专利|著作权|商标|版权|商业秘密|集成电路布图设计|植物新品种权|地理标志|署名权|盗版|侵害作品|仿冒品牌|作品.{0,6}许可",
    "诉讼程序": r"诉讼法|诉讼规则|诉讼程序|上诉|再审|审判监督|财产保全|行为保全|证据保全|管辖|回避|送达|起诉.{0,8}(期限|立案|受理|材料)|起诉状|立案.{0,8}(受理|审查|登记)|追加.{0,10}(当事人|被告|第三人)|共同(被告|原告|诉讼)|执行异议|执行申请|强制执行|撤诉|开庭|合议庭|诉讼费|谁.{0,5}被告|民事诉讼|仲裁(庭|协议|裁决|程序|申请)",
    "道路交通": r"道路交通|交通违法|交通肇事|交通事故|交警|公安机关交通管理|交通管理部门|机动车驾驶|驾驶证|驾照|驾驶人|违法记分|累积记分|醉驾|酒驾|机动车登记|非机动车|驾驶机动车|车牌|超速|闯红灯",
    "合同关系": r"合同(书|法|义务|责任|约定|纠纷|当事人|关系|期限|条款|效力|订立|履行|解除|终止|成立|无效|变更|撤销|到期|双方|一方)|[签订立解除订撤](合同|协议)|合同.{0,8}(解除|履行|约定|无效|成立|终止)|违反约定|约定.{0,14}(效力|义务|费用)|承租人|出租人|租赁合同|出卖人|买受人|定金|缔约|违约|格式条款|转借给|返程费用",
    "民事赔偿": r"赔偿损失|损失赔偿|损害赔偿|赔偿责任|侵权责任|人身损害|精神损害|依法赔偿|赔偿金|赔偿义务|损失.{0,10}赔偿|造成.{0,6}损失.{0,10}赔偿|要求赔偿|能.{0,5}索赔|赔多少钱|合理使用费|支付适当费用|医药费.{0,8}承担|误工费",
    "证据审查": r"证据.{0,8}(真实性|合法性|关联性|采信|证明力|审查)|审查.{0,6}证据|举证|质证|证人证言|证据链|鉴定意见|非法证据|证据规则|证据若干问题|证据不足|物证|书证|证据材料|取证|证明标准",
    "公共财政": r"预算法|财政预算|预算收入|预算支出|国库|退库|专项资金|财政资金|财政拨款|预算管理|预算执行|财政补助|财政部门.{0,8}(审批|拨付|支出)|转移支付|决算|政府债券",
    "涉外经贸": r"进出口|国际贸易|对外贸易|跨境.{0,6}(贸易|运输|支付)|海关|对外承包|外商投资|外资企业|中外合[资作]|涉外运输|外国公司.{0,8}运输|避免双重征税|海运协定|原产地|外汇管理|境内外.{0,5}(投资|交易)",
    "教育管理": r"教育法|招生|学校教育|学校管理|教育机构|教育行政部门|办学|学籍|受教育|义务教育|学校.{0,8}(学生|教职工)|教育行政|教师资格|教学管理|中小学生|学校处分",
    "文体旅游": r"旅游|旅行社|游客|导游|体育法|体育活动|体育项目|体育赛事|健身|营业性演出|演出团体|文化主管部门|文物保护|返程费用|旅行团",
    "劳动社保": r"劳动合同|劳动关系|劳动者|劳动仲裁|劳动争议|劳动法|劳动保障|劳务派遣|用人单位|工伤|伤残津贴|工资|加班费|欠薪|拖欠薪|社保|社会保险|养老保险|失业保险|医疗保险|生育保险|试用期|被辞退|辞职|被开除|最低工资",
    "金融业务": r"银行|贷款|放贷|借贷|借款|转贷|利率|高利贷|信用卡|借记卡|证券|期货|衍生品|基金份额|保险人|保险合同|保险公司|信托|金融机构|金融资产|支付账户|存款|融资|票据法|汇票|银行卡|还贷",
    "债权担保": r"抵押|质押|担保物权|担保法|担保人|保证人|保证合同|保证责任|留置权|反担保|优先受偿|一般保证|连带责任保证|财产担保",
    "婚姻继承": r"婚姻|离婚|结婚|配偶|夫妻|共同财产.{0,6}(分割|约定)|彩礼|抚养费|抚养权|监护权|遗嘱|遗赠|继承人|被继承人|法定继承|代位继承|遗产(继承|分割|管理)|家庭暴力|继承权|未成年子女",
    "资源环境": r"污染防治|生态环境|环境保护|排污|废[水气物]|自然资源|地质资料|自然保护区|土壤污染|噪声污染|大气污染|环境影响评价|耕地保护|土地管理法|建设用地|水资源|林地|矿产资源|海洋环境|渔业资源|野生动物|抗旱|森林法|草原法|排放标准",
}

# Alternate legal and everyday wording observed in the corpus and tune_train.
ADDITIONAL = {
    "主体登记": r"公司法|股份有限公司|有限责任公司|工商注册|工商变更|股权转让|公司设立|股东权|出资义务|验资",
    "公告公示": r"信息公开申请|公开申请|征地.{0,8}(公告|文件)|公示.{0,6}(名单|结果)|告知当事人",
    "行政许可": r"入学资格|申请(注册|备案).{0,8}(批准|核准)|资格审查|质量体系认证",
    "行政监管": r"卫生检疫|传染病防治|出境入境管理|突发事件应对|市场监督|质量监督|依法履行.{0,8}职责|组织实施.{0,6}监管",
    "生产经营安全": r"安全生产许可证|产品质量(法|监督)|特种作业|安全生产条件|产品质量发生|公路保护|防震减灾|防汛抗旱",
    "食药安全": r"药用辅料|医疗机构制剂|食品卫生|进口食品|国境卫生检疫",
    "刑事责任": r"盗窃|抢劫|抢夺|诈骗|偷东西|偷钱|犯罪所得|教唆.{0,10}(未成年人|偷窃)|罪名|追究刑责|免予刑事处罚",
    "物权与占有": r"居住权|质物|动产交付|动产登记|物业费|物业公司|物业服务|物业业主|相邻通行|相邻不动产|邻居.{0,30}(巷道|道路|通行)|遗失财物|拾得财物|土地承包|用益物权|通行权|征用.{0,8}不动产",
    "税费管理": r"船舶吨税|税款|消费税|车船税|个税",
    "信息系统": r"买卖.{0,5}个人信息|泄露.{0,5}个人信息|处理.{0,5}个人信息|收集.{0,5}个人信息|提供.{0,5}个人信息|网络信息安全",
    "行政争议": r"政府信息.{0,10}起诉|行政机关.{0,16}未履行|公安机关.{0,12}未施救|国家赔偿",
    "施行规则": r"(诉讼|请求)时效|从.{0,15}之日起计算|效力溯及",
    "知识产权": r"职务表演|权利管理信息|适当引用|技术措施.{0,8}(规避|避开)|知识成果|职务发明|技术许可|技术开发合同|邻接权|作品表演",
    "诉讼程序": r"公益诉讼|提起.{0,6}诉讼|如何.{0,5}起诉|能否起诉|可以起诉|海事诉讼|刑事案件.{0,4}程序|复核裁判|诉前调解|撤回起诉",
    "合同关系": r"(承揽|保管|仓储|租赁|承包|旅游|运输|技术开发|建设工程|施工|物业服务|供用电|买卖|委托|赠与|借款|担保|劳动|保险|居间|中介|行纪|客运|货运)合同|保管人|保管物|存货人|仓储物|仓单|仓储费|承揽人|定作人|发包人|工程款|工程价款|工程保修|质量保证金|竣工验收|补交.{0,5}电费|退全票|约定.{0,16}期限|履约|按约支付|债权转让|债务承担|债权人.{0,12}通知|无权代理|表见代理",
    "民事赔偿": r"民事赔偿|找谁赔偿|请求赔偿|要求.{0,10}赔偿|造成.{0,10}(伤害|损害)|侵权人|归责原则|医疗过错|医疗事故|人格权益|人格权|姓名权|名称权|肖像权|名誉权|隐私权|高空抛物|受伤.{0,14}责任|损害.{0,12}(承担|免责)|辱骂他人|精神损失|动物侵权",
    "证据审查": r"证明力|鉴定报告|鉴定意见|转账记录|交费确认|凭证资料|能否证明|足以证明|举证责任|审查认定.{0,5}证据",
    "涉外经贸": r"海商法|国际航行|国际货物|涉外民商事|涉外经济",
    "教育管理": r"入学|在校学生|学生欺凌|学生.{0,12}校外活动|学校.{0,8}(处分|赔偿)",
    "文体旅游": r"旅游者|包价旅游|旅行服务|旅客.{0,8}退票",
    "劳动社保": r"薪酬|拖欠.{0,6}薪|加班工资|休息休假|产假|经济补偿金|解除劳动|职业病|劳动能力鉴定",
    "金融业务": r"借据|欠条|借钱|还钱|征信|借款人|贷款人|借款利息|网贷|信用贷款|银行账户|结汇|售汇|保单",
    "债权担保": r"质权|设质|质物|担保责任|担保债务|动产留置|进行留置|财产留置|保证金.{0,8}担保|应收账款.{0,5}(质|担保)",
    "婚姻继承": r"非婚同居|非婚生|离婚诉讼|监护(人|资格|职责|争议|关系)|探望权|遗产|继承财产|扶养|赡养",
    "资源环境": r"征地|土地征收|征收土地|自然保护地|水污染|排放污染物|环境监管|废弃物处置|固体废物|土地使用.{0,5}审批",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--reviewed", type=Path, required=True, help="Existing chat-labelled sample directory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = load_dataset(args.dataset)
    queries = tune_train_queries(data["queries"], data["splits"])
    vocab_file = args.reviewed / "concept_vocab.json"
    concepts = load_concept_vocab(vocab_file)
    concept_ids = {c["name"]: c["concept_id"] for c in concepts}
    if concept_ids.keys() != RULES.keys():
        parser.error("the shared vocabulary does not match the local rules")
    patterns = [
        (concept_ids[name], re.compile("|".join(filter(None, (pattern, ADDITIONAL.get(name))))))
        for name, pattern in RULES.items()
    ]
    source = load_weak_labels(args.reviewed / ARTICLE_QUERY / "weak_labels.jsonl", concepts, ARTICLE_QUERY)
    reviewed = {
        key: {r[key]: r for r in source if key in r}
        for key in ("article_id", "query_id")
    }

    def label(rows, key):
        result = []
        for row in rows:
            text = f"{row['name']}\n{row['content']}" if key == "article_id" else row["text"]
            row_id = row[key]
            previous = reviewed[key].get(row_id)
            if previous is not None:
                if previous["text"] != text:
                    raise ValueError(f"reviewed text mismatch for {key}={row_id}")
                result.append(previous)
            else:
                normalized = re.sub(r"\s+|\\[nr]", "", text)
                tags = sorted(cid for cid, pattern in patterns if pattern.search(normalized))
                result.append({key: row_id, "text": text, "concepts": tags})
        if not reviewed[key].keys() <= {row[key] for row in result}:
            raise ValueError(f"reviewed {key} is not in the selected split")
        return result

    articles = label(data["corpus"], "article_id")
    query_rows = label(queries, "query_id")
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(vocab_file, args.output / "concept_vocab.json")
    save_weak_labels(args.output / ARTICLE_ONLY / "weak_labels.jsonl", articles)
    save_weak_labels(args.output / ARTICLE_QUERY / "weak_labels.jsonl", articles + query_rows)
    write_json(args.output / "unmatched_ids.json", {
        "article_ids": [r["article_id"] for r in articles if not r["concepts"]],
        "tune_train_query_ids": [r["query_id"] for r in query_rows if not r["concepts"]],
    })

    def summary(rows, key):
        counts = Counter(cid for row in rows for cid in row["concepts"])
        return {
            "rows": len(rows),
            "preserved_chat_labels": len(reviewed[key]),
            "empty": sum(not row["concepts"] for row in rows),
            "by_concept": {name: counts[cid] for name, cid in concept_ids.items()},
        }

    write_json(args.output / "annotation_summary.json", {
        "dataset_hash": data["dataset_hash"],
        "method": "local_concept_rules_with_preserved_chat_labels",
        "articles": summary(articles, "article_id"),
        "tune_train": summary(query_rows, "query_id"),
        "final_queries_annotated": 0,
    })
    print(args.output.resolve())


if __name__ == "__main__":
    main()
