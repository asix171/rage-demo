\# RAG Knowledge Assistant



基于 Python、千问 API 和向量检索的个人知识库问答实验项目。



\## 功能



\- 读取 `docs/` 下的文本资料并按段落切块

\- 使用 `text-embedding-v3` 将文本和问题转为向量

\- 通过余弦相似度检索最相关资料

\- 调用千问模型基于检索结果生成回答

\- 资料中没有答案时拒答，避免编造

\- 提供自动评估脚本，统计检索命中率、回答命中率和拒答正确率



\## 技术栈



\- Python 3

\- OpenAI 兼容 SDK

\- 千问 `qwen-plus`（生成回答）

\- 千问 `text-embedding-v3`（向量化）

\- 余弦相似度检索



\## 目录结构



```text

.

├── docs/

│   └── notes.txt

├── mini\_rag.py

├── eval\_rag.py

├── eval\_results.md

├── test\_embed.py

└── README.md

