import { useCallback, useEffect, useRef, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { postJSON, streamQuery } from '../api.js'
import { useApp } from '../store.jsx'
import { ChunkDrawer, DeptChips, Icon, Modal, ScoreBar, ScoreLegend, Spinner, useDocDrawer, useToast } from '../components.jsx'
import { SUGGESTIONS, baseName } from '../labels.js'

function UserMessage({ text }) {
  return (
    <div className="msg user">
      <div className="bubble-user">{text}</div>
    </div>
  )
}

function AssistantMessage({ msg, onOpen, onRetry, onReport, onWebSearch, busy, reporting, canReport, canWebSearch, badcaseHref }) {
  const hits = msg.hits || []
  const webHits = msg.webHits || []
  const [editing, setEditing] = useState(false)
  const [draft, setDraft] = useState('')

  const submitFeedback = (event) => {
    event.preventDefault()
    const feedback = draft.trim()
    if (!feedback) return
    onRetry(feedback)
    setEditing(false)
    setDraft('')
  }

  return (
    <div className="msg assistant">
      <div className="avatar">
        <Icon name="spark" size={16} />
      </div>
      <div className="assistant-card">
        {hits.length > 0 && (
          <details className="evidence">
            <summary>
              <span className="ev-title">
                <Icon name="chevron" size={13} />
                <Icon name="doc" size={14} /> {msg.task === 'koubo' ? '参考素材' : '检索依据'} {hits.length} 条
              </span>
              <span className="ev-side">
                <ScoreLegend bestScore={msg.bestScore} retrievalMs={msg.retrievalMs} />
                <span className="ev-hint" />
              </span>
            </summary>
            <div className="ev-list">
              {hits.map((hit, index) => (
                <button
                  key={hit.chunk_id}
                  className="ev-item"
                  onClick={() => onOpen(hit.doc_id, { chunkId: hit.chunk_id, title: hit.title })}
                >
                  <span className="ev-rank">{index + 1}</span>
                  <span className="ev-body">
                    <span className="ev-name">{hit.title}</span>
                    <span className="ev-src">{baseName(hit.source)}</span>
                    <span className="ev-text">{hit.text.replace(/\s+/g, ' ').slice(0, 120)}…</span>
                  </span>
                  <span className="ev-score">{hit.score.toFixed(3)}</span>
                  <ScoreBar score={hit.score} />
                </button>
              ))}
            </div>
          </details>
        )}

        {webHits.length > 0 && (
          <details className="evidence">
            <summary>
              <span className="ev-title">
                <Icon name="chevron" size={13} />
                <Icon name="search" size={14} /> 全网来源 {webHits.length} 条
              </span>
              <span className="ev-side">
                <span className="ev-hint" />
              </span>
            </summary>
            <div className="ev-list">
              {webHits.map((hit, index) => (
                <a
                  key={hit.link}
                  className="ev-item web-item"
                  href={hit.link}
                  target="_blank"
                  rel="noreferrer noopener"
                >
                  <span className="ev-rank">{index + 1}</span>
                  <span className="ev-body">
                    <span className="ev-name">{hit.title}</span>
                    <span className="ev-src">
                      {[hit.media, hit.publish_date].filter(Boolean).join(' · ') || hit.link}
                    </span>
                    <span className="ev-text">{(hit.snippet || '').slice(0, 120)}</span>
                  </span>
                  <span className="ev-score">
                    <Icon name="arrow" size={14} />
                  </span>
                </a>
              ))}
            </div>
          </details>
        )}

        <div className="answer-text">
          {msg.answer}
          {msg.streaming && <span className="caret" />}
          {!msg.answer && msg.streaming && (
            <span className="typing">
              <i />
              <i />
              <i />
            </span>
          )}
        </div>

        {msg.error && (
          <div className="inline-error">
            <Icon name="alert" /> {msg.error}
          </div>
        )}

        {msg.abstained && msg.sourceScope !== 'web' && (
          <div className="answer-note warn">
            <Icon name="alert" size={14} /> 库内依据不足，已按拒答策略处理，未调用大模型生成。
          </div>
        )}

        {msg.sourceScope === 'web' && !msg.streaming && (
          <div className="answer-note web">
            <Icon name="alert" size={14} /> 知识库内依据不足，以下为全网搜索结果（公开网页，非公司内部资料，未经审核）。
          </div>
        )}

        {msg.done && (
          <div className="answer-meta">
            {msg.citations?.length > 0 && (
              <span className="cites">
                引用
                {msg.citations.map((number) => {
                  if (msg.sourceScope === 'web') {
                    const hit = webHits[number - 1]
                    return hit ? (
                      <a
                        key={number}
                        href={hit.link}
                        target="_blank"
                        rel="noreferrer noopener"
                        title={hit.title}
                      >
                        [{number}]
                      </a>
                    ) : null
                  }
                  const hit = hits[number - 1]
                  return hit ? (
                    <button
                      key={number}
                      onClick={() => onOpen(hit.doc_id, { chunkId: hit.chunk_id, title: hit.title })}
                    >
                      [{number}]
                    </button>
                  ) : null
                })}
              </span>
            )}
            {msg.model && <span>{msg.model}</span>}
            {msg.tokens > 0 && <span>{msg.tokens} tokens</span>}
            <span>
              {msg.task === 'koubo'
                ? '口播生成'
                : msg.sourceScope === 'web'
                  ? `全网来源 ${webHits.length} 条`
                  : hits.length > 0
                    ? `依据 ${hits.length} 条`
                    : '无检索结果'}
            </span>
          </div>
        )}

        {msg.done && !msg.streaming && (
          <div className="answer-actions">
            <button
              type="button"
              className="action-btn"
              onClick={() => onRetry(null)}
              disabled={busy}
              title="用同一个问题重新走一遍检索与生成"
            >
              <Icon name="refresh" size={13} /> {msg.sourceScope === 'web' ? '重新搜索' : '重新检索'}
            </button>
            {canWebSearch && msg.abstained && msg.sourceScope !== 'web' && (
              <button
                type="button"
                className="action-btn web-search-btn"
                onClick={onWebSearch}
                disabled={busy}
                title="知识库没有足够依据时，可改为调用外部搜索（结果非内部资料）"
              >
                <Icon name="search" size={13} /> 库内不足，去全网搜索
              </button>
            )}
            <button
              type="button"
              className={`action-btn${editing ? ' active' : ''}`}
              onClick={() => setEditing((value) => !value)}
              disabled={busy}
            >
              反馈修改
            </button>
            {canReport &&
              (msg.reported ? (
                <Link className="action-btn reported" to={badcaseHref}>
                  <Icon name="check" size={13} /> 已记入 badcase 库
                </Link>
              ) : (
                <button
                  type="button"
                  className="action-btn"
                  onClick={onReport}
                  disabled={busy || reporting}
                  title="反馈后仍不满意：把这条问答记入 badcase 库，供后续修正"
                >
                  {reporting ? <Spinner size={12} /> : null} 仍不满意
                </button>
              ))}
            {msg.feedback && <span className="retry-note">已按反馈重写</span>}
          </div>
        )}

        {editing && (
          <form className="feedback-form" onSubmit={submitFeedback}>
            <textarea
              rows={2}
              maxLength={300}
              value={draft}
              onChange={(event) => setDraft(event.target.value)}
              placeholder={
                msg.task === 'koubo'
                  ? '哪里不满意？例如：不要复述资料，直接写成口播稿，语气再亲切一点'
                  : '哪里不满意？例如：只讲流程步骤，不要展开政策背景'
              }
              aria-label="修改意见"
            />
            <div className="feedback-foot">
              <span>{draft.length}/300</span>
              <button type="submit" className="btn btn-primary btn-sm" disabled={busy || !draft.trim()}>
                按意见重新生成
              </button>
            </div>
          </form>
        )}
      </div>
    </div>
  )
}

export default function Chat() {
  const { scenario, scenarioMeta, dept, setDept, deptOptions, demoMode, llmConfigured, pathFor } = useApp()
  const toast = useToast()
  const [params, setParams] = useSearchParams()
  const [messages, setMessages] = useState([])
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState(false)
  const [reportingIndex, setReportingIndex] = useState(-1)
  const [confirmWebIndex, setConfirmWebIndex] = useState(-1)
  const started = useRef(false)
  const bottomRef = useRef(null)
  const drawer = useDocDrawer()

  const patchLast = useCallback((patch) => {
    setMessages((prev) => {
      if (!prev.length) return prev
      const next = [...prev]
      const last = next[next.length - 1]
      if (last.role !== 'assistant') return prev
      const value = typeof patch === 'function' ? patch(last) : patch
      next[next.length - 1] = { ...last, ...value }
      return next
    })
  }, [])

  const ask = useCallback(
    async (raw) => {
      const question = (raw || '').trim()
      if (!question) return
      if (question.length < 2) {
        // 后端 min_length=2，提前拦住，别让用户吃一串 422 JSON
        toast('问题至少 2 个字，再补充一点吧', 'error')
        return
      }
      setBusy(true)
      setInput('')
      setMessages((prev) => [
        ...prev,
        { role: 'user', text: question },
        {
          role: 'assistant',
          task: 'kb_qa',
          question,
          feedback: null,
          hits: [],
          webHits: [],
          sourceScope: 'kb',
          bestScore: 0,
          retrievalMs: null,
          answer: '',
          streaming: true,
          done: false,
          abstained: false,
          error: '',
          citations: [],
          tokens: 0,
          model: null,
          reported: false,
        },
      ])
      try {
        await streamQuery(
          { question, scenario, dept: dept || null, top_k: 5 },
          {
            onRetrieval: (data) =>
              patchLast({
                task: data.task || 'kb_qa',
                hits: data.hits || [],
                bestScore: data.best_score,
                retrievalMs: data.retrieval_ms,
                abstained: !!data.abstained,
              }),
            onToken: (text) => patchLast((prev) => ({ answer: (prev.answer || '') + text })),
            onDone: (data) =>
              patchLast({
                streaming: false,
                done: true,
                citations: data.citations || [],
                tokens: data.tokens || 0,
                model: data.model || null,
              }),
          },
        )
      } catch (err) {
        patchLast({ streaming: false, done: true, error: err.message })
      } finally {
        setBusy(false)
      }
    },
    [scenario, dept, patchLast, toast],
  )

  // 原地重跑某一条回答：同一问题、同一任务路由，可选带上修改意见。
  // 不新起一条消息，是因为用户要对比的是"这一版改得对不对"，而不是堆历史。
  const regenerate = useCallback(
    async (index, feedback) => {
      const target = messages[index]
      if (!target || target.role !== 'assistant' || !target.question) return
      setBusy(true)
      setMessages((prev) => {
        const next = [...prev]
        next[index] = {
          ...next[index],
          feedback: feedback || null,
          sourceScope: target.sourceScope === 'web' ? 'web' : 'kb',
          hits: [],
          webHits: [],
          bestScore: 0,
          retrievalMs: null,
          answer: '',
          streaming: true,
          done: false,
          abstained: false,
          error: '',
          citations: [],
          tokens: 0,
          model: null,
          reported: false,
        }
        return next
      })
      const patchAt = (patch) => {
        setMessages((prev) => {
          const next = [...prev]
          const current = next[index]
          if (!current || current.role !== 'assistant') return prev
          const value = typeof patch === 'function' ? patch(current) : patch
          next[index] = { ...current, ...value }
          return next
        })
      }
      try {
        await streamQuery(
          {
            question: target.question,
            scenario,
            dept: dept || null,
            top_k: 5,
            task: target.task,
            feedback: feedback || null,
            scope: target.sourceScope === 'web' ? 'web' : 'kb',
          },
          {
            onRetrieval: (data) =>
              patchAt({
                task: data.task || target.task,
                hits: data.hits || [],
                webHits: data.web_hits || [],
                sourceScope: data.source_scope || 'kb',
                bestScore: data.best_score,
                retrievalMs: data.retrieval_ms,
                abstained: !!data.abstained,
              }),
            onToken: (text) => patchAt((prev) => ({ answer: (prev.answer || '') + text })),
            onDone: (data) =>
              patchAt({
                streaming: false,
                done: true,
                citations: data.citations || [],
                tokens: data.tokens || 0,
                model: data.model || null,
              }),
          },
        )
      } catch (err) {
        patchAt({ streaming: false, done: true, error: err.message })
      } finally {
        setBusy(false)
      }
    },
    [messages, scenario, dept],
  )

  // 拒答后的全网兜底：必须用户在弹窗里二次确认才触发；失败时恢复原来的拒答内容。
  const searchWeb = useCallback(
    async (index) => {
      const target = messages[index]
      if (!target || target.role !== 'assistant' || !target.question) return
      setConfirmWebIndex(-1)
      setBusy(true)
      const patchAt = (patch) => {
        setMessages((prev) => {
          const next = [...prev]
          const current = next[index]
          if (!current || current.role !== 'assistant') return prev
          const value = typeof patch === 'function' ? patch(current) : patch
          next[index] = { ...current, ...value }
          return next
        })
      }
      setMessages((prev) => {
        const next = [...prev]
        next[index] = {
          ...next[index],
          sourceScope: 'web',
          hits: [],
          webHits: [],
          bestScore: 0,
          retrievalMs: null,
          answer: '',
          streaming: true,
          done: false,
          error: '',
          citations: [],
          tokens: 0,
          model: null,
          feedback: null,
          reported: false,
        }
        return next
      })
      try {
        await streamQuery(
          {
            question: target.question,
            scenario,
            dept: dept || null,
            top_k: 5,
            task: 'kb_qa',
            scope: 'web',
          },
          {
            onRetrieval: (data) =>
              patchAt({
                sourceScope: 'web',
                webHits: data.web_hits || [],
                retrievalMs: data.retrieval_ms,
              }),
            onToken: (text) => patchAt((prev) => ({ answer: (prev.answer || '') + text })),
            onDone: (data) =>
              patchAt({
                streaming: false,
                done: true,
                citations: data.citations || [],
                tokens: data.tokens || 0,
                model: data.model || null,
              }),
          },
        )
      } catch (err) {
        patchAt({
          streaming: false,
          done: true,
          sourceScope: 'kb',
          webHits: [],
          answer: target.answer,
          error: err.message,
        })
        toast(err.message, 'error')
      } finally {
        setBusy(false)
      }
    },
    [messages, scenario, dept, toast],
  )

  // 「仍不满意」才落库：反馈只是改写指令，改完仍不行才是真正的 badcase。
  const reportBadcase = useCallback(
    async (index) => {
      const target = messages[index]
      if (!target || !target.question) return
      setReportingIndex(index)
      try {
        await postJSON('/api/badcases', {
          question: target.question,
          answer: target.answer || '',
          feedback: target.feedback || '',
          task: target.task,
          scenario,
          dept: dept || null,
          hits: (target.hits || []).map((hit) => ({
            chunk_id: hit.chunk_id,
            title: hit.title,
            source: hit.source,
            score: hit.score,
          })),
        })
        setMessages((prev) => {
          const next = [...prev]
          if (next[index]) next[index] = { ...next[index], reported: true }
          return next
        })
        toast('已记入 badcase 库，可在「Badcase 库」里查看')
      } catch (err) {
        toast(err.message, 'error')
      } finally {
        setReportingIndex(-1)
      }
    },
    [messages, scenario, dept, toast],
  )

  // 从首页带着 ?q= 跳过来时自动问一次。清掉参数，避免刷新重复发问。
  useEffect(() => {
    const question = params.get('q')
    if (!question || started.current) return
    started.current = true
    setParams({}, { replace: true })
    ask(question)
  }, [params, setParams, ask])

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' })
  }, [messages])

  const suggestions = SUGGESTIONS[scenario] || []

  return (
    <div className="page chat-page">
      <div className="chat-head container-narrow">
        <div>
          <span className="eyebrow">
            <Icon name="spark" size={14} /> {scenarioMeta.label || '知识库'}
          </span>
          <h1>智能问答</h1>
          <p className="sub">回答基于库内文档，每条依据都能点开原文核对；依据不足时会明确拒答。</p>
        </div>
        <div className="chat-controls">
          <span className="control-label">
            <Icon name="shield" size={14} /> 提问身份（部门）
          </span>
          <DeptChips value={dept} options={deptOptions} onChange={setDept} includeAll={!demoMode} />
          <span className="control-hint">
            {demoMode
              ? '演示环境必须选择部门，检索只会命中该部门可见的文档'
              : '不选部门 = 不做权限过滤；上线时由登录态注入'}
          </span>
        </div>
      </div>

      <div className="chat-stream container-narrow">
        {messages.length === 0 ? (
          <div className="welcome-card">
            <span className="welcome-mark">
              <Icon name="spark" size={24} />
            </span>
            <h2>你好，我是{scenarioMeta.label || '知识库'}助手</h2>
            <p>可以直接提问，也可以从下面这些问题开始：</p>
            <div className="suggest-row">
              {suggestions.map((item) => (
                <button key={item} className="suggest" onClick={() => ask(item)}>
                  {item}
                </button>
              ))}
            </div>
          </div>
        ) : (
          messages.map((message, index) =>
            message.role === 'user' ? (
              <UserMessage key={index} text={message.text} />
            ) : (
              <AssistantMessage
                key={index}
                msg={message}
                onOpen={drawer.open}
                onRetry={(feedback) => regenerate(index, feedback)}
                onReport={() => reportBadcase(index)}
                onWebSearch={() => setConfirmWebIndex(index)}
                busy={busy}
                reporting={reportingIndex === index}
                canReport={!demoMode}
                canWebSearch={!demoMode && llmConfigured}
                badcaseHref={pathFor('/badcases')}
              />
            ),
          )
        )}
        <div ref={bottomRef} />
      </div>

      <div className="composer-wrap">
        <form
          className="composer"
          onSubmit={(event) => {
            event.preventDefault()
            ask(input)
          }}
        >
          <textarea
            rows={1}
            value={input}
            placeholder="输入你的问题，Enter 发送，Shift + Enter 换行"
            onChange={(event) => setInput(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === 'Enter' && !event.shiftKey) {
                event.preventDefault()
                ask(input)
              }
            }}
            aria-label="问题输入"
          />
          <button className="send-btn" type="submit" disabled={busy || !input.trim()} aria-label="发送">
            {busy ? <Spinner size={18} /> : <Icon name="send" size={20} />}
          </button>
        </form>
        <p className="composer-hint">
          {llmConfigured ? '答案由大模型基于检索结果生成，可能存在偏差，请以原文为准' : 'LLM 未配置：当前只返回检索依据'}
          {demoMode && ' · 只读演示环境'}
        </p>
      </div>

      <ChunkDrawer target={drawer.target} onClose={drawer.close} />

      <Modal
        open={confirmWebIndex >= 0}
        title="改为全网搜索？"
        onClose={() => {
          if (!busy) setConfirmWebIndex(-1)
        }}
        footer={
          <>
            <button className="btn btn-ghost" onClick={() => setConfirmWebIndex(-1)} disabled={busy}>
              取消
            </button>
            <button className="btn btn-primary" onClick={() => searchWeb(confirmWebIndex)} disabled={busy}>
              {busy ? <Spinner size={16} /> : <Icon name="search" size={16} />} 确认全网搜索
            </button>
          </>
        }
      >
        <p>知识库里没有找到足够依据。确认后会调用外部搜索服务，把公开网页结果交给大模型作答。</p>
        <p className="modal-note">
          结果来自公开互联网，不是公司内部资料、未经审核；每条结论会标注来源链接，请点开原始网页核对。
        </p>
      </Modal>
    </div>
  )
}
