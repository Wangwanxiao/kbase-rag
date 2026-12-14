export const DEPT_LABELS = {
  cs: '客服',
  aftersales: '售后',
  logistics: '物流',
  member: '会员',
  risk: '风控',
  finance: '财务',
  hr: '人力',
  ops: '运营',
}

export const DOC_TYPE_LABELS = {
  manual: '手册 / 制度',
  case: '案例',
  expert_qa: '专家问答',
}

export const DOC_TYPE_TONES = {
  manual: 'indigo',
  case: 'amber',
  expert_qa: 'teal',
}

export const VERSION_STATUS = {
  ready: { label: '已入库', tone: 'green' },
  processing: { label: '解析中', tone: 'amber' },
  failed: { label: '解析失败', tone: 'red' },
}

export function deptLabel(code) {
  return DEPT_LABELS[code] || code
}

export function formatTime(iso) {
  if (!iso) return '-'
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return iso
  return date.toLocaleString('zh-CN', {
    year: 'numeric', month: '2-digit', day: '2-digit',
    hour: '2-digit', minute: '2-digit',
  })
}

export function formatSize(bytes) {
  if (!bytes && bytes !== 0) return '-'
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`
}

export function baseName(path) {
  if (!path) return ''
  const parts = String(path).split(/[\\/]/)
  return parts[parts.length - 1]
}

export const SUGGESTIONS = {
  ecom: [
    '七天无理由退货的时限是多久？',
    '商品一般多久发货？',
    '发票怎么开具？',
    '会员积分有什么用？',
  ],
}
