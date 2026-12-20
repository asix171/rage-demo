from openai import OpenAI

client = OpenAI(
    api_key="",
    base_url="https://maas.qianwenaiapi.com/compatible-mode/v1",
)

# 常见向量模型名，逐个试，看哪个能用
for model_name in ["text-embedding-v3", "text-embedding-v2", "bge-m3"]:
    try:
        resp = client.embeddings.create(
            model=model_name,
            input="虚拟环境用于隔离项目依赖"
        )
        vec = resp.data[0].embedding
        print(f"成功: {model_name}, 向量维度={len(vec)}, 前3个数={vec[:3]}")
        break
    except Exception as e:
        print(f"失败: {model_name} -> {type(e).__name__}: {e}")