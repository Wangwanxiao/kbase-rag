"""文档注册表的纯逻辑测试：临时目录里的 SQLite，不连 Milvus、不下模型。

注册表回答的是 Milvus 回答不了的问题：第几版、谁传的、解析成功没、删没删。
这里覆盖最容易回归的四个行为：版本号自增、sha 去重、软删不复活、播种幂等。
"""

from __future__ import annotations

from pathlib import Path

from kbase.registry import Registry


def _make_registry(tmp_path: Path) -> Registry:
    return Registry(path=tmp_path / "registry.db")


def _add_doc(reg: Registry, doc_id: str = "doc-a", *, scenario: str = "ecom") -> None:
    reg.create_document(doc_id=doc_id, title="测试文档", doc_type="manual",
                        scenario=scenario, dept_scope=["cs", "finance"], current_version=1)
    reg.add_version(doc_id=doc_id, version=1, filename="a.md",
                    stored_path="/tmp/a.md", sha256="abc123", size_bytes=10)
    reg.finish_version(doc_id, 1, chunk_count=3)


# ── 基本读写 ────────────────────────────────────────────────────────────
def test_create_and_get_roundtrip(tmp_path: Path) -> None:
    reg = _make_registry(tmp_path)
    _add_doc(reg)
    doc = reg.get("doc-a")
    assert doc is not None
    assert doc["title"] == "测试文档"
    assert doc["dept_scope"] == ["cs", "finance"]           # JSON 列解码回列表
    assert doc["status"] == "active"


def test_list_documents_joins_current_version(tmp_path: Path) -> None:
    reg = _make_registry(tmp_path)
    _add_doc(reg)
    docs = reg.list_documents("ecom")
    assert len(docs) == 1
    assert docs[0]["filename"] == "a.md"
    assert docs[0]["chunk_count"] == 3
    assert docs[0]["version_status"] == "ready"
    assert reg.list_documents("legacy") == []               # 场景隔离


# ── 版本 ────────────────────────────────────────────────────────────────
def test_next_version_increments(tmp_path: Path) -> None:
    reg = _make_registry(tmp_path)
    _add_doc(reg)
    assert reg.next_version("doc-a") == 2
    reg.add_version(doc_id="doc-a", version=2, filename="a_v2.md",
                    stored_path="/tmp/a_v2.md", sha256="def456", size_bytes=20)
    reg.finish_version("doc-a", 2, chunk_count=4)
    assert reg.next_version("doc-a") == 3
    versions = reg.versions("doc-a")
    assert [v["version"] for v in versions] == [2, 1]      # 新的在前
    assert versions[0]["chunk_count"] == 4


def test_failed_version_keeps_error(tmp_path: Path) -> None:
    reg = _make_registry(tmp_path)
    _add_doc(reg)
    reg.add_version(doc_id="doc-a", version=2, filename="bad.pdf",
                    stored_path="/tmp/bad.pdf", sha256="bad", size_bytes=1)
    reg.finish_version("doc-a", 2, error="扫描版 PDF 需要 OCR")
    version = reg.versions("doc-a")[0]
    assert version["status"] == "failed"
    assert "OCR" in version["error"]


def test_has_sha_detects_duplicate_content(tmp_path: Path) -> None:
    reg = _make_registry(tmp_path)
    _add_doc(reg)
    assert reg.has_sha("doc-a", "abc123") is True
    assert reg.has_sha("doc-a", "zzz") is False


# ── 软删 ────────────────────────────────────────────────────────────────
def test_mark_deleted_hides_from_default_list(tmp_path: Path) -> None:
    reg = _make_registry(tmp_path)
    _add_doc(reg)
    reg.mark_deleted("doc-a")
    assert reg.list_documents("ecom") == []
    assert len(reg.list_documents("ecom", include_deleted=True)) == 1
    assert reg.get("doc-a")["status"] == "deleted"


def test_restore_document_after_reupload(tmp_path: Path) -> None:
    """删了再传同一份文件要能复活（上传接口对此有依赖）。"""
    reg = _make_registry(tmp_path)
    _add_doc(reg)
    reg.mark_deleted("doc-a")
    reg.restore_document("doc-a")
    doc = reg.get("doc-a")
    assert doc["status"] == "active"
    assert doc["deleted_at"] is None
    assert [d["doc_id"] for d in reg.list_documents("ecom")] == ["doc-a"]


# ── 语料播种 ────────────────────────────────────────────────────────────
CORPUS_MD = """---
doc_id: ecom-test-01
title: 播种测试文档
doc_type: manual
dept_scope: [cs, finance]
version: 1
---

# 播种测试文档

正文够长就行，注册表只读元数据不解析正文。
"""


def test_seed_is_idempotent(tmp_path: Path) -> None:
    corpus = tmp_path / "docs"
    corpus.mkdir()
    (corpus / "01_test.md").write_text(CORPUS_MD, encoding="utf-8")

    reg = _make_registry(tmp_path)
    assert reg.seed_from_corpus("ecom", corpus, {"ecom-test-01": 7}) == 1
    # 第二次启动：同一份语料不能重复登记
    assert reg.seed_from_corpus("ecom", corpus, {"ecom-test-01": 7}) == 0

    doc = reg.get("ecom-test-01")
    assert doc["title"] == "播种测试文档"
    assert doc["dept_scope"] == ["cs", "finance"]
    assert doc["current_version"] == 1
    assert reg.versions("ecom-test-01")[0]["chunk_count"] == 7


def test_seed_does_not_revive_deleted_docs(tmp_path: Path) -> None:
    """部署时删掉的文档，重启后不能被语料播种悄悄复活。"""
    corpus = tmp_path / "docs"
    corpus.mkdir()
    (corpus / "01_test.md").write_text(CORPUS_MD, encoding="utf-8")

    reg = _make_registry(tmp_path)
    reg.seed_from_corpus("ecom", corpus, {})
    reg.mark_deleted("ecom-test-01")
    reg.seed_from_corpus("ecom", corpus, {})
    assert reg.get("ecom-test-01")["status"] == "deleted"
    assert reg.list_documents("ecom") == []


def test_seed_missing_dir_is_noop(tmp_path: Path) -> None:
    reg = _make_registry(tmp_path)
    assert reg.seed_from_corpus("ecom", tmp_path / "nope", {}) == 0
