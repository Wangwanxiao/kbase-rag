import { useCallback, useEffect, useState } from 'react'
import { getJSON } from '../api.js'
import { useApp } from '../store.jsx'
import {
  Badge,
  ChunkDrawer,
  DeptChips,
  DocTypeBadge,
  EmptyState,
  Icon,
  Skeleton,
  useDocDrawer,
} from '../components.jsx'
import { baseName, deptLabel } from '../labels.js'

export default function Kb() {
  const { scenario, scenarioMeta, dept, setDept, deptOptions, demoMode } = useApp()
  const [data, setData] = useState(null)
  const [error, setError] = useState('')
  const [filter, setFilter] = useState('')
  const drawer = useDocDrawer()

  const load = useCallback(() => {
    let alive = true
    setData(null)
    setError('')
    const qs = new URLSearchParams({ scenario })
    if (dept) qs.set('dept', dept)
    getJSON(`/kb/docs?${qs}`)
      .then((payload) => {
        if (alive) setData(payload)
      })
      .catch((err) => {
        if (alive) setError(err.message)
      })
    return () => {
      alive = false
    }
  }, [scenario, dept])

  useEffect(load, [load])

  const keyword = filter.trim().toLowerCase()
  const docs = (data?.docs || []).filter(
    (doc) =>
      !keyword ||
      doc.title.toLowerCase().includes(keyword) ||
      baseName(doc.source).toLowerCase().includes(keyword),
  )

  return (
    <div className="page kb-page">
      <div className="container">
        <div className="page-head">
          <div>
            <span className="eyebrow">
              <Icon name="book" size={14} /> {scenarioMeta.label || '知识库'}
            </span>
            <h1>知识库</h1>
            <p className="sub">
              {demoMode
                ? '演示环境按部门只读浏览：选择部门后只会看到该部门可见的文档。'
                : '浏览全部已入库文档与分块原文，支持按部门过滤。'}
            </p>
          </div>
          <div className="head-stats">
            <span>
              <b>{data?.total_docs ?? '—'}</b> 文档
            </span>
            <span>
              <b>{data?.total_chunks?.toLocaleString?.() ?? data?.total_chunks ?? '—'}</b> 分块
            </span>
          </div>
        </div>

        <div className="toolbar">
          <DeptChips value={dept} options={deptOptions} onChange={setDept} includeAll={!demoMode} />
          <label className="search-field">
            <Icon name="search" size={16} />
            <input
              value={filter}
              onChange={(event) => setFilter(event.target.value)}
              placeholder="按标题或文件名筛选"
              aria-label="筛选文档"
            />
          </label>
        </div>

        {error && (
          <div className="inline-error">
            <Icon name="alert" /> {error}
          </div>
        )}

        {!data && !error && (
          <div className="doc-grid">
            {Array.from({ length: 6 }).map((_, index) => (
              <div key={index} className="doc-card skeleton-card">
                <Skeleton rows={3} />
              </div>
            ))}
          </div>
        )}

        {data && docs.length === 0 && (
          <EmptyState
            title={keyword ? '没有匹配的文档' : '当前部门暂无可见文档'}
            desc={keyword ? '换个关键词试试，或清空筛选。' : '上传文档并选择该部门可见后就会出现在这里。'}
          />
        )}

        {data && docs.length > 0 && (
          <div className="doc-grid">
            {docs.map((doc) => (
              <button key={doc.doc_id} className="doc-card" onClick={() => drawer.open(doc.doc_id)}>
                <div className="doc-top">
                  <DocTypeBadge type={doc.doc_type} />
                  <span className="doc-chunks">{doc.chunk_count} 块</span>
                </div>
                <h3>{doc.title}</h3>
                <p className="doc-src">{baseName(doc.source)}</p>
                <div className="doc-depts">
                  {(doc.dept_scope || []).slice(0, 4).map((code) => (
                    <Badge key={code} tone="slate">
                      {deptLabel(code)}
                    </Badge>
                  ))}
                  {(doc.dept_scope || []).length > 4 && (
                    <Badge tone="slate">+{(doc.dept_scope || []).length - 4}</Badge>
                  )}
                </div>
              </button>
            ))}
          </div>
        )}
      </div>

      <ChunkDrawer target={drawer.target} onClose={drawer.close} />
    </div>
  )
}
