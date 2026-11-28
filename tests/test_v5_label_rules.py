from scripts.build_labels_v5 import RULES, STRICT, rule_rows


def test_transport_debt_and_parcel_loss_are_different_label_evidence():
    rules = rule_rows(RULES)
    article, query = rules["运输欠费与货物留置"]
    assert article.search("托运人不支付运费的，承运人对相应的运输货物享有留置权。")
    assert query.search("没付运费，运输公司扣留了货物怎么办？")
    assert not query.search("我寄出的快递丢失了，可以赔吗？")
    assert not STRICT["快递遗失与迟延"].search("没付运费，运输公司扣留了货物怎么办？")
    assert STRICT["快递遗失与迟延"].search("我寄出的快递丢失了，可以赔吗？")


def test_neighbor_drainage_is_supported_from_both_sides():
    article, query = rule_rows(RULES)["相邻排水与管线损害"]
    assert article.search("不动产权利人因用水、排水、通行、铺设管线等利用相邻不动产的，应当尽量避免造成损害。")
    assert query.search("楼上洗衣机漏水到我家，怎么办？")
    assert not query.search("邻居要从我的道路通行，怎么办？")
