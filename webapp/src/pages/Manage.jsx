import { useCallback, useEffect, useRef, useState } from 'react'
import { deleteDocument, getJSON, uploadDocument } from '../api.js'
import { useApp } from '../store.jsx'
import {
  Badge,
  ChunkDrawer,
  DeptChips,
  DocTypeBadge,
  Drawer,
  EmptyState,
  Icon,
  Modal,
  Skeleton,
  Spinner,
  StatusBadge,
  useDocDrawer,
  useToast,
} from '../components.jsx'
import { DOC_TYPE_LABELS, deptLabel, formatSize, formatTime } from '../labels.js'

const ACCEPT = '.md,.txt,.pdf,.docx'

function DocRow({ doc, canWrite, uploading, onOpenChunks, onVersions, onUploadVersion, onDelete }) {
  const deleted = doc.status === 'deleted'
  return (
    <article className={`doc-row ${deleted ? 'is-deleted' : ''}`}>
      <div className="doc-row-main">
        <div className="doc-row-title">
          <h3>{doc.title}</h3>
          <DocTypeBadge type={doc.doc_type} />
          <StatusBadge status={doc.version_status} />
          {deleted && <Badge tone="red">已删除</Badge>}
        </div>
        <p className="doc-row-meta">
          <span>v{doc.current_version ?? '-'}</span>
          <span>{doc.filename || '-'}</span>
          <span>{doc.chunk_count ?? 0} 块</span>
          <span>{formatSize(doc.size_bytes)}</span>
          <span>更新 {formatTime(doc.updated_at)}</span>
        </p>
        <div className="doc-depts">
          {(doc.dept_scope || []).map((code) => (
            <Badge key={code} tone="slate">
              {deptLabel(code)}
            </Badge>
          ))}
        </div>
      </div>
      <div className="doc-row-actions">
        <button className="btn btn-ghost btn-sm" onClick={() => onOpenChunks(doc)}>
          <Icon name="doc" size={15} /> 查看分块
        </button>
        <button className="btn btn-ghost btn-sm" onClick={() => onVersions(doc)}>
          <Icon name="clock" size={15} /> 版本历史
        </button>
        {canWrite && !deleted && (
          <>
            <label className={`btn btn-ghost btn-sm file-btn ${uploading ? 'btn-disabled' : ''}`}>
              {uploading ? <Spinner size={14} /> : <Icon name="upload" size={15} />} 新版本
              <input
                className="file-btn-input"
                type="file"
                accept={ACCEPT}
                disabled={uploading}
                onChange={(event) => {
                  const picked = event.target.files?.[0] || null
                  event.target.value = ''
                  onUploadVersion(doc, picked)
                }}
              />
            </label>
            <button className="btn btn-danger btn-sm" onClick={() => onDelete(doc)}>
              <Icon name="trash" size={15} /> 删除
            </button>
          </>
        )}
      </div>
    </article>
  )
}

function UploadPanel({ onUploaded }) {
  const { scenario, deptOptions } = useApp()
  const toast = useToast()
  const inputRef = useRef(null)
  const [file, setFile] = useState(null)
  const [title, setTitle] = useState('')
  const [docType, setDocType] = useState('manual')
  const [depts, setDepts] = useState(() => (deptOptions.length ? [...deptOptions] : []))
  const [drag, setDrag] = useState(false)
  const [busy, setBusy] = useState(false)

  // 部门选项变化时，勾选状态重置为"全部部门"
  useEffect(() => {
    setDepts(deptOptions.length ? [...deptOptions] : [])
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [scenario])

  const toggleDept = (code) => {
    setDepts((prev) => (prev.includes(code) ? prev.filter((item) => item !== code) : [...prev, code]))
  }

  const submit = async (event) => {
    event.preventDefault()
    if (!file) {
      toast('请先选择要上传的文件', 'error')
      return
    }
    if (!depts.length) {
      toast('至少选择一个可见部门', 'error')
      return
    }
    setBusy(true)
    try {
      const form = new FormData()
      form.append('file', file)
      form.append('scenario', scenario)
      if (title.trim()) form.append('title', title.trim())
      form.append('doc_type', docType)
      form.append('dept_scope', depts.join(','))
      const result = await uploadDocument(form)
      toast(`已入库「${result.doc.title}」：${result.chunks} 个分块`)
      setFile(null)
      setTitle('')
      if (inputRef.current) inputRef.current.value = ''
      onUploaded()
    } catch (err) {
      toast(err.message, 'error')
    } finally {
      setBusy(false)
    }
  }

  return (
    <form className="upload-panel" onSubmit={submit}>
      <div className="panel-head">
        <h2>上传新文档</h2>
        <p>解析 → 切分 → 向量化 → 入库，一步完成</p>
      </div>

      <div
        className={`dropzone ${drag ? 'drag' : ''} ${file ? 'has-file' : ''}`}
        onDragOver={(event) => {
          event.preventDefault()
          setDrag(true)
        }}
        onDragLeave={() => setDrag(false)}
        onDrop={(event) => {
          event.preventDefault()
          setDrag(false)
          const dropped = event.dataTransfer.files?.[0]
          if (dropped) setFile(dropped)
        }}
      >
        {/* 原生 input 铺满上传区：真实点击直接落在 input 上，
            不依赖 JS 去点隐藏元素（内嵌浏览器/部分环境会拦截合成点击） */}
        <input
          ref={inputRef}
          className="dropzone-input"
          type="file"
          accept={ACCEPT}
          aria-label="选择要上传的文件"
          onChange={(event) => {
            const picked = event.target.files?.[0] || null
            event.target.value = ''
            if (picked) setFile(picked)
          }}
        />
        <span className="dropzone-icon">
          <Icon name="upload" size={22} />
        </span>
        {file ? (
          <>
            <b>{file.name}</b>
            <small>{formatSize(file.size)} · 点击可更换文件</small>
          </>
        ) : (
          <>
            <b>拖拽文件到这里，或点击选择</b>
            <small>支持 Markdown / TXT / PDF / DOCX，单文件 ≤ 20MB</small>
          </>
        )}
      </div>

      <label className="field">
        <span>文档标题（可选，默认取文件名）</span>
        <input value={title} onChange={(event) => setTitle(event.target.value)} placeholder="例如：2026 年售后政策" />
      </label>

      <label className="field">
        <span>文档类型</span>
        <select value={docType} onChange={(event) => setDocType(event.target.value)}>
          {Object.entries(DOC_TYPE_LABELS).map(([value, label]) => (
            <option key={value} value={value}>
              {label}
            </option>
          ))}
        </select>
      </label>

      <div className="field">
        <span>可见部门（默认全部，可多选）</span>
        <div className="check-chips">
          {deptOptions.map((code) => {
            const active = depts.includes(code)
            return (
              <label key={code} className={`chip ${active ? 'active' : ''}`}>
                <input type="checkbox" hidden checked={active} onChange={() => toggleDept(code)} />
                {deptLabel(code)}
              </label>
            )
          })}
        </div>
      </div>

      <button className="btn btn-primary btn-block" type="submit" disabled={busy}>
        {busy ? <Spinner size={16} /> : <Icon name="upload" size={16} />}
        {busy ? '解析并入库中…' : '上传并入库'}
      </button>
      <p className="panel-hint">
        同名文档不会自动合并：新文档请直接上传，更新已有文档请用列表里的「新版本」按钮。
      </p>
    </form>
  )
}

export default function Manage() {
  const { loading, scenario, scenarioMeta, dept, setDept, deptOptions, demoMode } = useApp()
  const toast = useToast()
  const [docs, setDocs] = useState(null)
  const [error, setError] = useState('')
  const [showDeleted, setShowDeleted] = useState(false)
  const [uploadingId, setUploadingId] = useState('')
  const [versionDoc, setVersionDoc] = useState(null)
  const [versions, setVersions] = useState(null)
  const [versionError, setVersionError] = useState('')
  const [confirmDoc, setConfirmDoc] = useState(null)
  const [deleting, setDeleting] = useState(false)
  const drawer = useDocDrawer()

  const load = useCallback(() => {
    // /health 返回前 scenario 还是空串：此时请求会被服务端拒绝，等场景确定再发
    if (!scenario) return () => {}
    let alive = true
    setDocs(null)
    setError('')
    const qs = new URLSearchParams({ scenario })
    if (dept) qs.set('dept', dept)
    if (showDeleted) qs.set('include_deleted', 'true')
    getJSON(`/api/documents?${qs}`)
      .then((payload) => {
        if (alive) setDocs(payload.docs)
      })
      .catch((err) => {
        if (alive) setError(err.message)
      })
    return () => {
      alive = false
    }
  }, [scenario, dept, showDeleted])

  useEffect(load, [load])

  useEffect(() => {
    if (!versionDoc) return
    let alive = true
    setVersions(null)
    setVersionError('')
    getJSON(`/api/documents/${encodeURIComponent(versionDoc.doc_id)}/versions`)
      .then((payload) => {
        if (alive) setVersions(payload.versions)
      })
      .catch((err) => {
        if (alive) setVersionError(err.message)
      })
    return () => {
      alive = false
    }
  }, [versionDoc])

  const uploadVersion = async (doc, file) => {
    if (!file) return
    setUploadingId(doc.doc_id)
    try {
      const form = new FormData()
      form.append('file', file)
      form.append('scenario', doc.scenario)
      form.append('doc_id', doc.doc_id)
      form.append('title', doc.title)
      form.append('doc_type', doc.doc_type)
      form.append('dept_scope', (doc.dept_scope || []).join(','))
      const result = await uploadDocument(form)
      toast(`「${doc.title}」v${result.version} 已入库：${result.chunks} 个分块`)
      load()
    } catch (err) {
      toast(err.message, 'error')
    } finally {
      setUploadingId('')
    }
  }

  const remove = async () => {
    if (!confirmDoc) return
    setDeleting(true)
    try {
      await deleteDocument(confirmDoc.doc_id)
      toast(`已删除「${confirmDoc.title}」，相关分块已从检索库移除`)
      setConfirmDoc(null)
      load()
    } catch (err) {
      toast(err.message, 'error')
    } finally {
      setDeleting(false)
    }
  }

  return (
    <div className="page manage-page">
      <div className="container">
        <div className="page-head">
          <div>
            <span className="eyebrow">
              <Icon name="upload" size={14} /> {scenarioMeta.label || '知识库'} · 文档全流程
            </span>
            <h1>文档管理</h1>
            <p className="sub">上传解析入库、更新为新版本、下线删除；历史版本文件留档可查。</p>
          </div>
          <div className="head-actions">
            <label className="switch">
              <input
                type="checkbox"
                checked={showDeleted}
                onChange={(event) => setShowDeleted(event.target.checked)}
              />
              <span className="switch-track">
                <span className="switch-thumb" />
              </span>
              显示已删除
            </label>
            <button className="btn btn-ghost btn-sm" onClick={load}>
              <Icon name="refresh" size={15} /> 刷新
            </button>
          </div>
        </div>

        {demoMode && (
          <div className="banner">
            <Icon name="shield" size={16} />
            演示环境为只读模式：上传、新版本与删除已关闭，可直接浏览文档与版本历史。
          </div>
        )}

        <div className={`manage-grid ${demoMode ? 'readonly' : ''}`}>
          {!loading && !demoMode && <UploadPanel onUploaded={load} />}

          <div className="manage-list">
            <div className="list-toolbar">
              <DeptChips value={dept} options={deptOptions} onChange={setDept} includeAll={!demoMode} />
              <span className="list-count">{docs ? `${docs.length} 份文档` : '加载中…'}</span>
            </div>

            {error && (
              <div className="inline-error">
                <Icon name="alert" /> {error}
              </div>
            )}

            {!docs && !error && (
              <div className="row-list">
                {Array.from({ length: 4 }).map((_, index) => (
                  <div key={index} className="doc-row skeleton-card">
                    <Skeleton rows={2} />
                  </div>
                ))}
              </div>
            )}

            {docs && docs.length === 0 && (
              <EmptyState
                title="还没有文档"
                desc={demoMode ? '该部门暂无可见文档。' : '从左侧上传第一份文档，几秒后就能在问答里被检索到。'}
              />
            )}

            {docs && docs.length > 0 && (
              <div className="row-list">
                {docs.map((doc) => (
                  <DocRow
                    key={doc.doc_id}
                    doc={doc}
                    canWrite={!loading && !demoMode}
                    uploading={uploadingId === doc.doc_id}
                    onOpenChunks={(item) => drawer.open(item.doc_id, { title: item.title })}
                    onVersions={(item) => setVersionDoc(item)}
                    onUploadVersion={uploadVersion}
                    onDelete={setConfirmDoc}
                  />
                ))}
              </div>
            )}
          </div>
        </div>
      </div>

      <ChunkDrawer target={drawer.target} onClose={drawer.close} />

      <Drawer
        open={!!versionDoc}
        onClose={() => setVersionDoc(null)}
        title={`版本历史 · ${versionDoc?.title || ''}`}
        subtitle="历史文件保留在服务器上传目录，向量库只保留当前版本的块"
      >
        {versionError && (
          <div className="inline-error">
            <Icon name="alert" /> {versionError}
          </div>
        )}
        {!versions && !versionError && <Skeleton rows={4} />}
        {versions && (
          <div className="version-list">
            {versions.map((version) => (
              <article
                key={version.version}
                className={`version-item ${version.version === versionDoc?.current_version ? 'current' : ''}`}
              >
                <div className="version-head">
                  <b>v{version.version}</b>
                  <StatusBadge status={version.status} />
                  {version.version === versionDoc?.current_version && <Badge tone="indigo">当前版本</Badge>}
                </div>
                <p>
                  {version.filename} · {formatSize(version.size_bytes)} · {version.chunk_count} 块
                </p>
                <p className="version-time">{formatTime(version.created_at)}</p>
                {version.error && <p className="version-error">失败原因：{version.error}</p>}
              </article>
            ))}
          </div>
        )}
      </Drawer>

      <Modal
        open={!!confirmDoc}
        title="确认删除文档"
        onClose={() => {
          if (!deleting) setConfirmDoc(null)
        }}
        footer={
          <>
            <button className="btn btn-ghost" onClick={() => setConfirmDoc(null)} disabled={deleting}>
              取消
            </button>
            <button className="btn btn-danger-solid" onClick={remove} disabled={deleting}>
              {deleting ? <Spinner size={16} /> : <Icon name="trash" size={16} />} 确认删除
            </button>
          </>
        }
      >
        <p>
          将删除「<b>{confirmDoc?.title}</b>」的 {confirmDoc?.chunk_count ?? 0} 个分块，并立即从检索结果中消失。
        </p>
        <p className="modal-note">
          这是软删除：原始文件与版本记录仍保留在服务器，接口上可通过 include_deleted 查询；界面不提供撤销入口。
        </p>
      </Modal>
    </div>
  )
}
