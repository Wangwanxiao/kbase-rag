import { useCallback, useEffect, useState } from 'react'
import { getJSON, patchJSON } from '../api.js'
import { useApp } from '../store.jsx'
import { Badge, EmptyState, Icon, Skeleton, Spinner, useToast } from '../components.jsx'
import { deptLabel, formatTime } from '../labels.js'

const TASK_LABELS = { kb_qa: '知识问答', koubo: '口播生成' }
const STATUS_META = {
  open: { label: '待处理', tone: 'amber' },
  fixed: { label: '已修复', tone: 'green' },
}
const FILTERS = [
  { key: '', label: '全部' },
  { key: 'open', label: '待处理' },
  { key: 'fixed', label: '已修复' },
]

function BadcaseCard({ item, demoMode, updating, onToggle }) {
  const status = STATUS_META[item.status] || STATUS_META.open
  return (
    <article className={`badcase-card ${item.status === 'fixed' ? 'is-fixed' : ''}`}>
      <div className="badcase-head">
        <h3>{item.question}</h3>
        <div className="badcase-meta">
          <Badge tone="indigo">{TASK_LABELS[item.task] || item.task}</Badge>
          {item.dept && <Badge tone="slate">{deptLabel(item.dept)}</Badge>}
          <Badge tone={status.tone}>{status.label}</Badge>
          <span className="badcase-time">
            #{item.id} · {formatTime(item.created_at)}
          </span>
        </div>
      </div>

      {item.feedback && (
        <p className="badcase-feedback">
          <b>修改意见</b>
          {item.feedback}
        </p>
      )}

      <details className="badcase-answer">
        <summary>查看当时的回答（{(item.answer || '').length} 字）</summary>
        <p>{item.answer || '（当时没有生成答案：可能未配置模型，或已按拒答策略处理）'}</p>
      </details>

      {(item.hits || []).length > 0 && (
        <div className="badcase-hits">
          <span className="badcase-hits-label">当时依据</span>
          {item.hits.map((hit, index) => (
            <span className="badcase-hit" key={`${hit.chunk_id || index}-${index}`}>
              {hit.title || hit.source || hit.chunk_id || '未命名分块'}
              <b>{Number(hit.score || 0).toFixed(3)}</b>
            </span>
          ))}
        </div>
      )}

      {!demoMode && (
        <div className="badcase-actions">
          <button className="btn btn-ghost btn-sm" onClick={onToggle} disabled={updating}>
            {updating ? (
              <Spinner size={14} />
            ) : (
              <Icon name={item.status === 'open' ? 'check' : 'refresh'} size={14} />
            )}
            {item.status === 'open' ? '标记已修复' : '重新打开'}
          </button>
        </div>
      )}
    </article>
  )
}

export default function Badcases() {
  const { scenario, scenarioMeta, demoMode } = useApp()
  const toast = useToast()
  const [status, setStatus] = useState('')
  const [cases, setCases] = useState(null)
  const [error, setError] = useState('')
  const [updatingId, setUpdatingId] = useState(0)

  const load = useCallback(() => {
    // /health 返回前 scenario 还是空串：此时请求会被服务端拒绝，等场景确定再发
    if (!scenario) return () => {}
    let alive = true
    setCases(null)
    setError('')
    const qs = new URLSearchParams({ scenario })
    if (status) qs.set('status', status)
    getJSON(`/api/badcases?${qs}`)
      .then((payload) => {
        if (alive) setCases(payload.cases)
      })
      .catch((err) => {
        if (alive) setError(err.message)
      })
    return () => {
      alive = false
    }
  }, [scenario, status])

  useEffect(load, [load])

  const toggle = async (item) => {
    const next = item.status === 'open' ? 'fixed' : 'open'
    setUpdatingId(item.id)
    try {
      await patchJSON(`/api/badcases/${item.id}`, { status: next })
      toast(next === 'fixed' ? `#${item.id} 已标记修复` : `#${item.id} 已重新打开`)
      load()
    } catch (err) {
      toast(err.message, 'error')
    } finally {
      setUpdatingId(0)
    }
  }

  return (
    <div className="page badcases-page">
      <div className="container">
        <div className="page-head">
          <div>
            <span className="eyebrow">
              <Icon name="alert" size={14} /> {scenarioMeta.label || '知识库'} · 质量闭环
            </span>
            <h1>Badcase 库</h1>
            <p className="sub">
              问答页反馈后点「仍不满意」的记录都会落在这里：问题、当时的回答、修改意见与检索依据，
              作为补语料、改提示词、加评测题的输入。
            </p>
          </div>
          <div className="head-actions">
            <button className="btn btn-ghost btn-sm" onClick={load}>
              <Icon name="refresh" size={15} /> 刷新
            </button>
          </div>
        </div>

        {demoMode && (
          <div className="banner">
            <Icon name="shield" size={16} />
            演示环境为只读模式：可以查看已记录的 badcase，不能新增或修改状态。
          </div>
        )}

        <div className="badcase-toolbar">
          <div className="filter-chips">
            {FILTERS.map((filter) => (
              <button
                key={filter.key}
                className={`chip ${status === filter.key ? 'active' : ''}`}
                onClick={() => setStatus(filter.key)}
              >
                {filter.label}
              </button>
            ))}
          </div>
          <span className="list-count">{cases ? `${cases.length} 条` : '加载中…'}</span>
        </div>

        {error && (
          <div className="inline-error">
            <Icon name="alert" /> {error}
          </div>
        )}

        {!cases && !error && (
          <div className="badcase-list">
            {Array.from({ length: 3 }).map((_, index) => (
              <div key={index} className="badcase-card skeleton-card">
                <Skeleton rows={2} />
              </div>
            ))}
          </div>
        )}

        {cases && cases.length === 0 && (
          <EmptyState
            icon="check"
            title={
              status === 'fixed'
                ? '还没有已修复的 badcase'
                : status === 'open'
                  ? '没有待处理的 badcase'
                  : '还没有 badcase'
            }
            desc="问答页里对回答不满意，先点「反馈修改」；改完仍不行，再点「仍不满意」，就会记录到这里。"
          />
        )}

        {cases && cases.length > 0 && (
          <div className="badcase-list">
            {cases.map((item) => (
              <BadcaseCard
                key={item.id}
                item={item}
                demoMode={demoMode}
                updating={updatingId === item.id}
                onToggle={() => toggle(item)}
              />
            ))}
          </div>
        )}
      </div>
    </div>
  )
}
