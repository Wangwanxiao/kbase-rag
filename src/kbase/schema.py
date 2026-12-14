"""Milvus collection schema 定义。

除 embedding 向量外，元数据字段（doc_type / equipment / line / dept_scope）
承担过滤职责：先按向量找相似，再用这些字段收缩范围，部门权限靠 dept_scope 下推。

当前只建稠密向量；换混合检索需要重建 collection，相关字段已一次性留好。
"""

from __future__ import annotations

from pymilvus import DataType

from .config import settings

# 单个分块正文的最大长度。Milvus VARCHAR 上限是 65535 字节，
# 中文 UTF-8 一个字占 3 字节，所以这里按字算留了余量
MAX_TEXT_BYTES = 65535

# 文档类型枚举：上传接口据此校验
#   manual    手册/制度类，权威依据，回答必须引用
#   case      案例/工单类，经验参考
#   expert_qa 问答沉淀，口径补充
DOC_TYPES = ("manual", "case", "expert_qa")

# 字段清单：(字段名, 类型, 额外参数, 说明)；用于打印与单测校验，真正建表在 store.py
FIELDS_DOC = [
    ("id", DataType.INT64, {"is_primary": True, "auto_id": True}, "自增主键，Milvus 自己发号"),
    ("chunk_id", DataType.VARCHAR, {"max_length": 128}, "doc_id#序号，人读的幂等标识"),
    ("doc_id", DataType.VARCHAR, {"max_length": 128}, "文档唯一编号，删旧插新靠它"),
    ("source", DataType.VARCHAR, {"max_length": 512}, "原始文件名，做引用溯源展示"),
    ("title", DataType.VARCHAR, {"max_length": 256}, "章节/条目标题"),
    ("text", DataType.VARCHAR, {"max_length": MAX_TEXT_BYTES}, "分块原文，喂给 LLM 的就是它"),
    ("doc_type", DataType.VARCHAR, {"max_length": 32}, "manual / case / expert_qa"),
    ("equipment", DataType.VARCHAR, {"max_length": 64}, "业务域，过滤维度"),
    ("line", DataType.VARCHAR, {"max_length": 32}, "组织范围，过滤维度"),
    ("dept_scope", DataType.ARRAY, {"element_type": DataType.VARCHAR, "max_capacity": 16, "max_length": 32}, "可见部门，权限下推用"),
    ("doc_version", DataType.INT64, {}, "文档版本号，增量更新时比对"),
    ("updated_at", DataType.INT64, {}, "入库时间戳（秒）"),
    ("char_count", DataType.INT64, {}, "分块字数，用来观察切分粒度分布"),
    ("embedding", DataType.FLOAT_VECTOR, {"dim": settings.embedding_dim}, f"{settings.embedding_dim} 维稠密向量"),
]

# HNSW 索引参数：metric 用余弦相似度；M 是节点邻居数，越大越准越占内存；
# efConstruction 是建图候选队列长度，越大建库越慢、召回越高
INDEX_PARAMS = {
    "metric_type": "COSINE",
    "index_type": "HNSW",
    "params": {"M": 16, "efConstruction": 200},
}

# 查询期参数：ef 越大越准越慢。检索时临时传给 Milvus
SEARCH_PARAMS = {"metric_type": "COSINE", "params": {"ef": 64}}
