"""kbase —— 电商知识库 RAG（Milvus 稠密检索 + 编号引用问答 + 离线评测）。

模块按数据流排列：
    config      读 .env，全局唯一配置入口
    schema      Milvus 表结构与索引参数
    loaders     文件 → RawDoc（元数据 + 正文）
    chunking    RawDoc → Chunk（结构感知切分）
    embeddings  Chunk 文本 → 向量（本地 bge / OpenAI 兼容）
    store       建表、先删后插、增量版本查询
    search      问题 → Top-K Hit（带过滤下推）
    llm         资料 + 问题 → 带编号引用的答案
    evaluator   golden set → hit_rate / MRR
    pipeline    装配以上模块
    cli         命令行入口
"""

__all__ = ["config", "schema", "loaders", "chunking", "embeddings", "store", "search", "llm", "evaluator", "pipeline"]
__version__ = "0.1.0"
