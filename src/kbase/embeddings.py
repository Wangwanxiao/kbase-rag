"""Embedding：把中文文本编码成向量。

Milvus 不存原文语义，只存这些向量；搜索时把问题也编码成向量，
然后按距离找最近的 K 个分块，这就是向量检索。

两种后端，接口一致，切配置就能换：
  local  —— 本机 CPU 跑 bge-small-zh-v1.5。数据不出机器，离线也能跑，零成本。
  openai —— 任何 OpenAI 兼容的 /embeddings 接口（DashScope、或自建的 bge-m3 服务）。
"""

from __future__ import annotations

import os

from .config import settings

# bge 系列做中文检索时的官方建议：给"查询"加一句指令前缀，
# 告诉模型"这句话是要拿去检索文章的"，而不是"要生成下一句"。
# 加不加这句，同一模型的检索效果能差好几个点 —— 这是调 RAG 的第一个免费午餐。
BGE_QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："


class Embedder:
    """统一接口：批量向量化 + 单条查询向量化。"""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError

    def embed_query(self, text: str) -> list[float]:
        raise NotImplementedError

    @property
    def name(self) -> str:
        raise NotImplementedError


class LocalBgeEmbedder(Embedder):
    def __init__(self, model_name: str) -> None:
        # 必须在 import sentence_transformers 之前设好：huggingface_hub 在导入那一刻
        # 就把端点固化进 constants 了，之后再改环境变量没用。
        # 直连 huggingface.co 在国内开发机上表现为长时间挂死（不是报错，是没有响应），
        # 这比报错更难排查 —— 所以默认走镜像。
        if settings.hf_endpoint:
            os.environ.setdefault("HF_ENDPOINT", settings.hf_endpoint)

        # 延迟 import：sentence-transformers 会拉起 torch，导入很慢，
        # 放在函数里意味着"用云端 embedding 时根本不用等它加载"
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)
        self._model_name = model_name

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(
            texts,
            batch_size=32,             # 一次喂 32 段，CPU 上比逐条快很多
            normalize_embeddings=True,  # 长度归一化为 1，这样余弦相似度直接等于点积
            show_progress_bar=False,
        )
        return [v.tolist() for v in vectors]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([BGE_QUERY_INSTRUCTION + text])[0]

    @property
    def name(self) -> str:
        return f"local:{self._model_name}"


class OpenAICompatEmbedder(Embedder):
    def __init__(self, base_url: str, api_key: str, model: str) -> None:
        from openai import OpenAI

        self._client = OpenAI(base_url=base_url, api_key=api_key)
        self._model = model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        # 一次最多 10 条（DashScope 的限制），所以这里切片分批
        out: list[list[float]] = []
        for start in range(0, len(texts), 10):
            resp = self._client.embeddings.create(model=self._model, input=texts[start:start + 10])
            out.extend(item.embedding for item in resp.data)
        return out

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    @property
    def name(self) -> str:
        return f"openai-compat:{self._model}"


def build_embedder() -> Embedder:
    """工厂函数：根据配置决定用哪个后端。上层代码只管调接口，不关心是谁。"""
    if settings.embedding_provider == "openai":
        if not settings.embedding_base_url or not settings.embedding_api_key:
            raise RuntimeError(
                "EMBEDDING_PROVIDER=openai 但 EMBEDDING_BASE_URL/EMBEDDING_API_KEY 没配，"
                "改回 local 即可离线运行。"
            )
        return OpenAICompatEmbedder(
            settings.embedding_base_url, settings.embedding_api_key, settings.embedding_model
        )
    return LocalBgeEmbedder(settings.embedding_model)
