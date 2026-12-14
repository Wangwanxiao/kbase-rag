import { useEffect, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { getJSON } from '../api.js'
import { useApp } from '../store.jsx'
import { Icon } from '../components.jsx'
import { SUGGESTIONS } from '../labels.js'

const FEATURES = [
  {
    icon: 'shield',
    title: '权限下推到检索层',
    desc: '部门过滤条件随向量检索一起下发到 Milvus，越权文档根本不会进入候选集，而不是生成后再遮挡。',
  },
  {
    icon: 'doc',
    title: '回答可溯源',
    desc: '每条结论都附带原文分块与相似度分数，点击引用即可展开文档原文，便于核对与验收。',
  },
  {
    icon: 'alert',
    title: '依据不足就拒答',
    desc: '最高相似度低于阈值时不调用大模型，直接说明库内无依据，避免一本正经地编造。',
  },
  {
    icon: 'upload',
    title: '文档全流程',
    desc: '上传即解析入库，支持新版本覆盖、历史版本留档与软删除，向量库始终只保留当前版本。',
  },
]

export default function Home() {
  const { loading, health, scenario, scenarioMeta, dept, deptOptions, demoMode, llmConfigured, pathFor } =
    useApp()
  const [docs, setDocs] = useState(null)
  const [question, setQuestion] = useState('')
  const navigate = useNavigate()

  useEffect(() => {
    let alive = true
    setDocs(null)
    const qs = new URLSearchParams({ scenario })
    if (dept) qs.set('dept', dept)
    getJSON(`/api/documents?${qs}`)
      .then((data) => {
        if (alive) setDocs(data)
      })
      .catch(() => {
        if (alive) setDocs({ total: null })
      })
    return () => {
      alive = false
    }
  }, [scenario, dept])

  const ask = (text) => {
    const value = (text ?? question).trim()
    if (!value) return
    navigate(`${pathFor('/chat')}?q=${encodeURIComponent(value)}`)
  }

  const suggestions = SUGGESTIONS[scenario] || []

  return (
    <div className="page home-page">
      <section className="hero container">
        <div className="hero-copy">
          <span className="eyebrow">
            <Icon name="spark" size={14} />
            {scenarioMeta.label || '企业知识库'} · 私有化 RAG
          </span>
          <h1>
            把企业知识，
            <br />
            变成<span className="grad-text">每个人的即时答案</span>
          </h1>
          <p className="lede">
            面向内部员工的检索增强问答：按部门权限检索、回答附带原文出处，
            依据不足时明确拒答。文档上传、版本迭代与下线管理一站式完成。
          </p>
          <form
            className="hero-search"
            onSubmit={(event) => {
              event.preventDefault()
              ask()
            }}
          >
            <Icon name="search" size={20} />
            <input
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              placeholder={suggestions[0] ? `试试搜索：${suggestions[0]}` : '输入你的问题…'}
              aria-label="问题输入"
            />
            <button className="btn btn-primary" type="submit">
              开始提问 <Icon name="arrow" size={16} />
            </button>
          </form>
          <div className="suggest-row">
            {suggestions.slice(0, 3).map((item) => (
              <button key={item} className="suggest" onClick={() => ask(item)}>
                {item}
              </button>
            ))}
          </div>
        </div>

        <div className="hero-visual" aria-hidden="true">
          <div className="preview-card">
            <div className="preview-head">
              <span className="dot" />
              <span className="dot" />
              <span className="dot" />
              <span className="preview-title">知识助手</span>
            </div>
            <div className="preview-q">{suggestions[0] || '知识库里的制度怎么查？'}</div>
            <div className="preview-a">
              根据库内文档，该问题有明确依据。回答会先给出检索依据，再逐字流式生成结论，
              并标注可点击的引用编号。
            </div>
            <div className="preview-evidence">
              <span>
                <Icon name="doc" size={13} /> 制度原文 <b>0.87</b>
              </span>
              <span>
                <Icon name="doc" size={13} /> 相关案例 <b>0.81</b>
              </span>
            </div>
            <div className="preview-caret" />
          </div>
          <span className="float-pill p1">
            <Icon name="shield" size={13} /> 部门权限下推
          </span>
          <span className="float-pill p2">
            <Icon name="check" size={13} /> 回答可溯源
          </span>
          <span className="float-pill p3">
            <Icon name="alert" size={13} /> 拒答防幻觉
          </span>
        </div>
      </section>

      <section className="container stats">
        <div className="stat">
          <span className="stat-label">已收录文档</span>
          <strong className="stat-value">{docs?.total ?? '—'}</strong>
          <span className="stat-hint">按当前部门权限可见</span>
        </div>
        <div className="stat">
          <span className="stat-label">知识分块</span>
          <strong className="stat-value">{scenarioMeta.rows?.toLocaleString?.() ?? scenarioMeta.rows ?? '—'}</strong>
          <span className="stat-hint">向量库内的可检索片段</span>
        </div>
        <div className="stat">
          <span className="stat-label">可问部门</span>
          <strong className="stat-value">{deptOptions.length || '—'}</strong>
          <span className="stat-hint">检索时按部门过滤</span>
        </div>
        <div className="stat">
          <span className="stat-label">生成模型</span>
          <strong className={`stat-value ${llmConfigured ? '' : 'muted-value'}`}>
            {llmConfigured ? '已接入' : '仅检索'}
          </strong>
          <span className="stat-hint">
            {llmConfigured ? health?.llm?.model || 'LLM' : '未配置 Key，返回检索依据'}
          </span>
        </div>
      </section>

      <section className="container features">
        <div className="section-head">
          <h2>不是"把大模型接进来"那么简单</h2>
          <p>交付一个能验收的企业知识库，要处理的是权限、出处、拒答与文档生命周期。</p>
        </div>
        <div className="feature-grid">
          {FEATURES.map((item) => (
            <article key={item.title} className="feature-card">
              <span className="feature-icon">
                <Icon name={item.icon} size={20} />
              </span>
              <h3>{item.title}</h3>
              <p>{item.desc}</p>
            </article>
          ))}
        </div>
      </section>

      <section className="container cta-card">
        <div>
          <h2>{demoMode ? '浏览这份知识库里有什么' : '上传一份文档，几步就能被问到'}</h2>
          <p>
            {demoMode
              ? '演示环境为只读模式：可以直接提问和浏览知识库，上传与删除已关闭。'
              : '支持 Markdown / TXT / PDF / DOCX，上传后自动解析、切分、向量化入库；更新文档会自动覆盖旧版本分块。'}
          </p>
        </div>
        <div className="cta-actions">
          <Link className="btn btn-ghost" to={pathFor('/kb')}>
            <Icon name="book" size={16} /> 浏览知识库
          </Link>
          {!loading && !demoMode && (
            <Link className="btn btn-primary" to={pathFor('/manage')}>
              <Icon name="upload" size={16} /> 去上传文档
            </Link>
          )}
        </div>
      </section>
    </div>
  )
}
