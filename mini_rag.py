from pathlib import Path
import sys
import re
import math
from openai import OpenAI

client = OpenAI(
    api_key="",
    base_url="https://maas.qianwenaiapi.com/compatible-mode/v1",
)

EMBED_MODEL = "text-embedding-v3"
SIM_THRESHOLD = 0.40
_chunk_embeddings = {}


def load_chunks(docs_dir="docs"):
    chunks = []
    for path in Path(docs_dir).glob("*.txt"):
        text = path.read_text(encoding="utf-8")
        for i, para in enumerate(re.split(r"\n\s*\n", text)):
            para = para.strip()
            if para:
                chunks.append({
                    "source": path.name,
                    "id": i,
                    "text": para
                })
    return chunks


def get_embedding(text):
    resp = client.embeddings.create(
        model=EMBED_MODEL,
        input=text,
    )
    return resp.data[0].embedding


def cosine_similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def search(question, chunks, top_k=3):
    q_vec = get_embedding(question)
    scored = []

    for chunk in chunks:
        text = chunk["text"]
        if text not in _chunk_embeddings:
            _chunk_embeddings[text] = get_embedding(text)

        sim = cosine_similarity(q_vec, _chunk_embeddings[text])
        if sim >= SIM_THRESHOLD:
            scored.append((round(sim, 4), chunk))

    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:top_k]


def answer(question, hits):
    if not hits:
        return "未找到相关资料"

    context = "\n\n".join(chunk["text"] for _, chunk in hits)

    response = client.chat.completions.create(
        model="qwen-plus",
        messages=[
            {
                "role": "system",
                "content": "只根据下面资料回答。资料不足时明确说“未找到相关资料”，不要编造。\n\n资料：\n" + context
            },
            {"role": "user", "content": question},
        ],
    )
    return response.choices[0].message.content


def main():
    if len(sys.argv) < 2:
        print('用法: python mini_rag.py "你的问题"')
        return

    question = sys.argv[1]
    chunks = load_chunks()
    hits = search(question, chunks)

    if not hits:
        print("未找到相关资料")
        return

    print(answer(question, hits))
    print("\n--- 检索依据 ---")
    for score, chunk in hits:
        print(f"[{chunk['source']}#{chunk['id']}] 相似度={score}")
        print(chunk["text"])
        print("-" * 40)


if __name__ == "__main__":
    main()