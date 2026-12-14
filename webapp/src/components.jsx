import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react'
import { Link, NavLink, Outlet, useLocation } from 'react-router-dom'
import { getJSON } from './api.js'
import { useApp } from './store.jsx'
import { DOC_TYPE_LABELS, DOC_TYPE_TONES, VERSION_STATUS, deptLabel, baseName } from './labels.js'

const ICONS = {
  spark: <path d="M12 2l2.4 6.6L21 11l-6.6 2.4L12 20l-2.4-6.6L3 11l6.6-2.4L12 2z" />,
  search: (
    <path d="M10.5 3a7.5 7.5 0 015.9 12.1l4.3 4.3-1.4 1.4-4.3-4.3A7.5 7.5 0 1110.5 3zm0 2a5.5 5.5 0 100 11 5.5 5.5 0 000-11z" />
  ),
  send: <path d="M3.4 20.6l18-8.6-18-8.6.2 6.4 12.4 2.2-12.4 2.2-.2 6.4z" />,
  book: <path d="M4 4h6a3 3 0 013 3v13a3 3 0 00-3-3H4V4zm16 0h-6a3 3 0 00-3 3v13a3 3 0 013-3h6V4z" />,
  shield: <path d="M12 2l8 3v6c0 5-3.4 9.3-8 11-4.6-1.7-8-6-8-11V5l8-3z" />,
  upload: <path d="M12 3l5 5h-3v6h-4V8H7l5-5zM5 18h14v2H5z" />,
  trash: <path d="M9 3h6l1 2h4v2H4V5h4l1-2zM6 9h12l-1 12H7L6 9z" />,
  clock: <path d="M12 3a9 9 0 100 18 9 9 0 000-18zm1 4v5l4 2-.8 1.6L11 13V7h2z" />,
  close: <path d="M6.4 5L12 10.6 17.6 5 19 6.4 13.4 12 19 17.6 17.6 19 12 13.4 6.4 19 5 17.6 10.6 12 5 6.4z" />,
  arrow: <path d="M13 5l7 7-7 7-1.4-1.4 4.6-4.6H4v-2h12.2L11.6 6.4z" />,
  check: <path d="M9.5 16.2l-4-4L4 13.7l5.5 5.5L20 8.7l-1.5-1.5z" />,
  alert: <path d="M12 3l10 18H2L12 3zm0 5a1 1 0 00-1 1v5h2V9a1 1 0 00-1-1zm0 9a1.2 1.2 0 100 2.4 1.2 1.2 0 000-2.4z" />,
  refresh: (
    <path d="M17.65 6.35A7.95 7.95 0 0012 4a8 8 0 00-8 8h2a6 6 0 016-6c1.66 0 3.14.69 4.22 1.78L13 11h7V4l-2.35 2.35zM12 18c-1.66 0-3.14-.69-4.22-1.78L11 13H4v7l2.35-2.35A7.95 7.95 0 0012 20a8 8 0 008-8h-2a6 6 0 01-6 6z" />
  ),
  doc: <path d="M6 2h8l4 4v16H6V2zm7 1.5V7h3.5L13 3.5zM8 11h8v2H8v-2zm0 4h8v2H8v-2z" />,
  plus: <path d="M11 5h2v6h6v2h-6v6h-2v-6H5v-2h6z" />,
  chevron: <path d="M9.3 6.3L14.9 12l-5.6 5.7L8 16.3 12.1 12 8 7.7z" />,
}

export function Icon({ name, size = 18 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="currentColor" aria-hidden="true" className="icon">
      {ICONS[name] || ICONS.spark}
    </svg>
  )
}

export function Spinner({ size = 18 }) {
  return <span className="spinner" style={{ width: size, height: size }} aria-label="加载中" />
}

export function Badge({ tone = 'slate', children }) {
  return <span className={`badge badge-${tone}`}>{children}</span>
}

export function DocTypeBadge({ type }) {
  const label = DOC_TYPE_LABELS[type] || type || '未分类'
  return <Badge tone={DOC_TYPE_TONES[type] || 'slate'}>{label}</Badge>
}

export function StatusBadge({ status }) {
  const meta = VERSION_STATUS[status] || { label: status || '-', tone: 'slate' }
  return <Badge tone={meta.tone}>{meta.label}</Badge>
}

export function ScoreBar({ score }) {
  const width = Math.max(4, Math.min(100, Math.round((score || 0) * 100)))
  return (
    <span className="scorebar" title={`相似度 ${(score ?? 0).toFixed(3)}`}>
      <span className="scorebar-fill" style={{ width: `${width}%` }} />
    </span>
  )
}

export function Skeleton({ rows = 3 }) {
  return (
    <div className="skeleton">
      {Array.from({ length: rows }).map((_, i) => (
        <span key={i} className="sk-line" style={{ width: `${92 - i * 12}%` }} />
      ))}
    </div>
  )
}

export function EmptyState({ icon = 'doc', title, desc, action }) {
  return (
    <div className="empty">
      <span className="empty-icon">
        <Icon name={icon} size={26} />
      </span>
      <p className="empty-title">{title}</p>
      {desc && <p className="empty-desc">{desc}</p>}
      {action}
    </div>
  )
}

export function DeptChips({ value, options, onChange, includeAll = true, disabled = false }) {
  return (
    <div className="chips">
      {includeAll && (
        <button type="button" className={`chip ${!value ? 'active' : ''}`} disabled={disabled}
          onClick={() => onChange('')}>
          全部部门
        </button>
      )}
      {options.map((code) => (
        <button key={code} type="button" className={`chip ${value === code ? 'active' : ''}`}
          disabled={disabled} onClick={() => onChange(code)}>
          {deptLabel(code)}
        </button>
      ))}
    </div>
  )
}

export function ScoreLegend({ bestScore, retrievalMs }) {
  return (
    <span className="score-legend">
      最佳相似度 {(bestScore ?? 0).toFixed(3)}
      {retrievalMs != null && <> · 检索 {Math.round(retrievalMs)}ms</>}
      <ScoreBar score={bestScore} />
    </span>
  )
}

export function Header() {
  const { scenarioMeta, demoMode, pathFor } = useApp()
  return (
    <header className="site-header">
      <div className="container header-inner">
        <Link to={pathFor('/')} className="brand">
          <span className="brand-mark">
            <Icon name="spark" size={20} />
          </span>
          <span className="brand-text">
            <strong>星辰知识中心</strong>
            <small>企业知识库 · 智能问答</small>
          </span>
        </Link>

        <nav className="nav">
          <NavLink to={pathFor('/')} end>首页</NavLink>
          <NavLink to={pathFor('/chat')}>智能问答</NavLink>
          <NavLink to={pathFor('/kb')}>知识库</NavLink>
          <NavLink to={pathFor('/manage')}>文档管理</NavLink>
          <NavLink to={pathFor('/badcases')}>Badcase 库</NavLink>
        </nav>

        <div className="header-right">
          <span className="scenario-pill">{scenarioMeta.label || '知识库'}</span>
          {demoMode && <span className="demo-pill">只读演示</span>}
        </div>
      </div>
    </header>
  )
}

export function Footer() {
  const { health } = useApp()
  return (
    <footer className="site-footer">
      <div className="container footer-inner">
        <span>星辰商城 · 内部知识中心 · 私有化部署</span>
        <span className="footer-meta">
          {health?.embedding?.model || 'embedding'} · {health?.llm?.model || 'LLM'} · 全部回答可溯源
        </span>
      </div>
    </footer>
  )
}

function ScrollToTop() {
  const { pathname } = useLocation()
  useEffect(() => {
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }, [pathname])
  return null
}

export function Layout() {
  return (
    <div className="app-shell">
      <Header />
      <main className="site-main">
        <Outlet />
      </main>
      <Footer />
      <ScrollToTop />
    </div>
  )
}

export function BootScreen() {
  return (
    <div className="boot">
      <span className="boot-mark">
        <Icon name="spark" size={30} />
      </span>
      <p>正在连接知识服务…</p>
      <Spinner size={20} />
    </div>
  )
}

export function ErrorScreen({ message }) {
  return (
    <div className="boot">
      <span className="boot-mark error">
        <Icon name="alert" size={28} />
      </span>
      <p>服务暂时不可用</p>
      <p className="boot-detail">{message || '请确认后端已启动后刷新页面'}</p>
      <button className="btn btn-primary" onClick={() => window.location.reload()}>
        <Icon name="refresh" /> 重新加载
      </button>
    </div>
  )
}

// ── Toast ───────────────────────────────────────────────────────────────
const ToastContext = createContext(null)

export function ToastProvider({ children }) {
  const [items, setItems] = useState([])
  const seq = useRef(0)

  const toast = useCallback((message, tone = 'success') => {
    const id = ++seq.current
    setItems((prev) => [...prev, { id, message, tone }])
    setTimeout(() => setItems((prev) => prev.filter((item) => item.id !== id)), 3600)
  }, [])

  const value = useMemo(() => ({ toast }), [toast])
  return (
    <ToastContext.Provider value={value}>
      {children}
      <div className="toasts">
        {items.map((item) => (
          <div key={item.id} className={`toast toast-${item.tone}`}>
            <Icon name={item.tone === 'error' ? 'alert' : 'check'} size={16} />
            <span>{item.message}</span>
          </div>
        ))}
      </div>
    </ToastContext.Provider>
  )
}

export function useToast() {
  const ctx = useContext(ToastContext)
  if (!ctx) throw new Error('useToast 必须在 ToastProvider 内使用')
  return ctx.toast
}

// ── 抽屉 / 弹窗 ─────────────────────────────────────────────────────────
export function Drawer({ open, title, subtitle, onClose, children }) {
  useEffect(() => {
    if (!open) return
    const onKey = (event) => {
      if (event.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKey)
    document.body.classList.add('no-scroll')
    return () => {
      window.removeEventListener('keydown', onKey)
      document.body.classList.remove('no-scroll')
    }
  }, [open, onClose])

  if (!open) return null
  return (
    <div className="drawer-layer">
      <div className="drawer-backdrop" onClick={onClose} />
      <aside className="drawer" role="dialog" aria-modal="true" aria-label={title}>
        <header className="drawer-head">
          <div>
            <h3>{title}</h3>
            {subtitle && <p>{subtitle}</p>}
          </div>
          <button className="icon-btn" onClick={onClose} aria-label="关闭">
            <Icon name="close" />
          </button>
        </header>
        <div className="drawer-body">{children}</div>
      </aside>
    </div>
  )
}

export function Modal({ open, title, children, footer, onClose }) {
  useEffect(() => {
    if (!open) return
    const onKey = (event) => {
      if (event.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [open, onClose])

  if (!open) return null
  return (
    <div className="modal-layer" role="dialog" aria-modal="true" aria-label={title}>
      <div className="drawer-backdrop" onClick={onClose} />
      <div className="modal">
        <h3>{title}</h3>
        <div className="modal-body">{children}</div>
        {footer && <div className="modal-foot">{footer}</div>}
      </div>
    </div>
  )
}

// ── 分块抽屉（知识库 / 问答 / 文档管理共用） ─────────────────────────────
export function ChunkDrawer({ target, onClose }) {
  const { scenario, dept } = useApp()
  const [data, setData] = useState(null)
  const [error, setError] = useState('')

  useEffect(() => {
    if (!target) return
    let alive = true
    setData(null)
    setError('')
    const qs = new URLSearchParams({ scenario })
    if (dept) qs.set('dept', dept)
    getJSON(`/kb/docs/${encodeURIComponent(target.docId)}/chunks?${qs}`)
      .then((payload) => {
        if (alive) setData(payload)
      })
      .catch((err) => {
        if (alive) setError(err.message)
      })
    return () => {
      alive = false
    }
  }, [target, scenario, dept])

  return (
    <Drawer
      open={!!target}
      onClose={onClose}
      title={data?.doc?.title || target?.title || '文档详情'}
      subtitle={data ? `${data.doc.doc_type === 'manual' ? '手册 / 制度' : DOC_TYPE_LABELS[data.doc.doc_type] || data.doc.doc_type} · ${data.chunks.length} 个分块 · ${baseName(data.doc.source)}` : '加载中…'}
    >
      {error && (
        <div className="inline-error">
          <Icon name="alert" /> {error}
        </div>
      )}
      {!data && !error && <Skeleton rows={6} />}
      {data && (
        <div className="chunk-list">
          <div className="chunk-meta">
            <span>可见部门</span>
            <span className="dept-tags">
              {(data.doc.dept_scope || []).map((code) => (
                <Badge key={code} tone="slate">{deptLabel(code)}</Badge>
              ))}
            </span>
          </div>
          {data.chunks.map((chunk) => (
            <article key={chunk.chunk_id}
              className={`chunk-card ${target?.chunkId === chunk.chunk_id ? 'highlight' : ''}`}>
              <header>
                <span className="chunk-id">{chunk.chunk_id}</span>
                <span className="chunk-title">{chunk.title}</span>
              </header>
              <p>{chunk.text}</p>
            </article>
          ))}
        </div>
      )}
    </Drawer>
  )
}

export function useDocDrawer() {
  const [target, setTarget] = useState(null)
  const open = useCallback((docId, extra = {}) => setTarget({ docId, ...extra }), [])
  const close = useCallback(() => setTarget(null), [])
  return { target, open, close }
}
