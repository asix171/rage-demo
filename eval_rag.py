from pathlib import Path
from mini_rag import load_chunks, search, answer

QUESTIONS = [
    {"question": "虚拟环境的作用是什么", "keywords": ["隔离", "依赖", "冲突"], "answerable": True},
    {"question": "Windows 怎么激活虚拟环境", "keywords": ["activate", "Scripts"], "answerable": True},
    {"question": "怎么退出虚拟环境", "keywords": ["deactivate"], "answerable": True},
    {"question": "创建虚拟环境的命令是什么", "keywords": ["venv"], "answerable": True},
    {"question": "怎样让两个工程的第三方库互不影响", "keywords": ["隔离", "依赖", "冲突"], "answerable": True},
    {"question": "为什么不同项目装包会打架", "keywords": ["包版本", "冲突", "隔离"], "answerable": True},
    {"question": "Docker 怎么部署", "keywords": [], "answerable": False},
    {"question": "MySQL 索引怎么优化", "keywords": [], "answerable": False},
    {"question": "Windows 下怎么安装 MySQL", "keywords": [], "answerable": False},
]
REFUSE_WORDS = ["未找到", "资料不足", "无法回答", "没有相关", "未提供", "无法确定"]


def is_refusal(text):
    return any(w in text for w in REFUSE_WORDS)


def main():
    chunks = load_chunks()

    ans_total = sum(1 for q in QUESTIONS if q["answerable"])
    unans_total = sum(1 for q in QUESTIONS if not q["answerable"])

    ans_ret_hit = 0
    ans_ans_hit = 0
    unans_refuse = 0
    rows = []

    print(f"加载文本块数量: {len(chunks)}")
    print("=" * 60)

    for item in QUESTIONS:
        q = item["question"]
        hits = search(q, chunks)
        ans = answer(q, hits)

        context_text = "\n".join(chunk["text"] for _, chunk in hits)

        if item["answerable"]:
            ret_hit = any(k in context_text for k in item["keywords"])
            ans_hit = any(k in ans for k in item["keywords"])
            refused = None
            if ret_hit:
                ans_ret_hit += 1
            if ans_hit:
                ans_ans_hit += 1
        else:
            ret_hit = None
            ans_hit = None
            refused = is_refusal(ans)
            if refused:
                unans_refuse += 1

        rows.append({
            "question": q,
            "answerable": item["answerable"],
            "hit_count": len(hits),
            "top_score": hits[0][0] if hits else 0,
            "ret_hit": ret_hit,
            "ans_hit": ans_hit,
            "refused": refused,
            "answer": ans.strip().replace("\n", " ")
        })

        print(f"问题: {q}")
        print(f"类型: {'可回答' if item['answerable'] else '不可回答'}")
        print(f"检索块数: {len(hits)}, 最高分: {rows[-1]['top_score']}")
        print(f"回答: {rows[-1]['answer'][:160]}")
        print("-" * 60)

    ret_rate = ans_ret_hit / ans_total * 100 if ans_total else 0
    ans_rate = ans_ans_hit / ans_total * 100 if ans_total else 0
    refuse_rate = unans_refuse / unans_total * 100 if unans_total else 0

    print("汇总指标")
    print(f"检索命中率: {ans_ret_hit}/{ans_total} = {ret_rate:.1f}%")
    print(f"回答命中率: {ans_ans_hit}/{ans_total} = {ans_rate:.1f}%")
    print(f"拒答正确率: {unans_refuse}/{unans_total} = {refuse_rate:.1f}%")

    lines = [
        "# 自动评估结果",
        "",
        f"- 可回答问题数: {ans_total}",
        f"- 检索命中率: {ans_ret_hit}/{ans_total} ({ret_rate:.1f}%)",
        f"- 回答命中率: {ans_ans_hit}/{ans_total} ({ans_rate:.1f}%)",
        f"- 拒答正确率: {unans_refuse}/{unans_total} ({refuse_rate:.1f}%)",
        "",
        "| 问题 | 类型 | 检索块数 | 最高分 | 检索命中 | 回答命中 | 正确拒答 | 回答摘要 |",
        "|---|---|---:|---:|---|---|---|---|"
    ]

    for r in rows:
        t = "可答" if r["answerable"] else "不可答"
        rh = "-" if r["ret_hit"] is None else ("是" if r["ret_hit"] else "否")
        ah = "-" if r["ans_hit"] is None else ("是" if r["ans_hit"] else "否")
        rf = "-" if r["refused"] is None else ("是" if r["refused"] else "否")
        short_ans = r["answer"].replace("|", "/")[:60]
        lines.append(
            f"| {r['question']} | {t} | {r['hit_count']} | {r['top_score']} | {rh} | {ah} | {rf} | {short_ans} |"
        )

    Path("eval_results.md").write_text("\n".join(lines), encoding="utf-8")
    print("结果已保存到 eval_results.md")


if __name__ == "__main__":
    main()