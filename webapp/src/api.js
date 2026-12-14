// FastAPI 校验失败时 detail 是数组，直接 JSON.stringify 用户看不懂，
// 这里把常见校验翻成人话（字段名用接口里的英文，问题/反馈这类高频字段给了中文）。
const FIELD_LABELS = {
  question: '问题',
  feedback: '修改意见',
  answer: '回答',
  scenario: '场景',
  dept: '部门',
  task: '任务类型',
  status: '状态',
}

function humanizeDetail(detail) {
  if (!Array.isArray(detail)) return null
  return detail
    .map((item) => {
      const field = Array.isArray(item.loc) ? item.loc[item.loc.length - 1] : ''
      const label = FIELD_LABELS[field] || field || '参数'
      if (item.type === 'string_too_short') {
        return `${label}至少 ${item.ctx?.min_length ?? 2} 个字符`
      }
      if (item.type === 'string_too_long') {
        return `${label}不能超过 ${item.ctx?.max_length} 个字符`
      }
      return `${label}不合法：${item.msg || '校验未通过'}`
    })
    .join('；')
}

async function errorText(res) {
  try {
    const data = await res.json()
    if (typeof data.detail === 'string') return data.detail
    const humanized = humanizeDetail(data.detail)
    if (humanized) return humanized
    return JSON.stringify(data.detail || data)
  } catch {
    return `请求失败（${res.status}）`
  }
}

export async function getJSON(url) {
  const res = await fetch(url)
  if (!res.ok) throw new Error(await errorText(res))
  return res.json()
}

export async function uploadDocument(formData) {
  const res = await fetch('/api/documents/upload', { method: 'POST', body: formData })
  if (!res.ok) throw new Error(await errorText(res))
  return res.json()
}

export async function postJSON(url, body) {
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  if (!res.ok) throw new Error(await errorText(res))
  return res.json()
}

export async function patchJSON(url, body) {
  const res = await fetch(url, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  if (!res.ok) throw new Error(await errorText(res))
  return res.json()
}

export async function deleteDocument(docId) {
  const res = await fetch(`/api/documents/${encodeURIComponent(docId)}`, { method: 'DELETE' })
  if (!res.ok) throw new Error(await errorText(res))
  return res.json()
}

// POST + ReadableStream 手写 SSE 解析：EventSource 只支持 GET，
// 而问答参数（问题可能几百字）必须走请求体，所以不能用浏览器原生 EventSource。
export async function streamQuery(payload, handlers = {}) {
  const res = await fetch('/query/stream', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
  if (!res.ok) throw new Error(await errorText(res))

  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  for (;;) {
    const { value, done } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })

    let cut = buffer.indexOf('\n\n')
    while (cut >= 0) {
      const raw = buffer.slice(0, cut)
      buffer = buffer.slice(cut + 2)
      let event = 'message'
      let data = ''
      for (const line of raw.split('\n')) {
        if (line.startsWith('event:')) event = line.slice(6).trim()
        else if (line.startsWith('data:')) data += line.slice(5).trim()
      }
      if (data) {
        let parsed = null
        try {
          parsed = JSON.parse(data)
        } catch {
          parsed = null
        }
        if (parsed) {
          if (event === 'retrieval') handlers.onRetrieval?.(parsed)
          else if (event === 'token') handlers.onToken?.(parsed.text || '')
          else if (event === 'done') handlers.onDone?.(parsed)
        }
      }
      cut = buffer.indexOf('\n\n')
    }
  }
}
