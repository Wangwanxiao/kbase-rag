import { createContext, useContext, useEffect, useMemo, useState } from 'react'

const AppContext = createContext(null)

const DEPTS_KEY = 'kbase.depts'
const SCENARIO = 'ecom'

function readDepts() {
  try {
    return JSON.parse(localStorage.getItem(DEPTS_KEY) || '{}')
  } catch {
    return {}
  }
}

export function AppProvider({ children }) {
  const [health, setHealth] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [depts, setDepts] = useState(readDepts)

  const scenario = SCENARIO

  useEffect(() => {
    let alive = true
    setLoading(true)
    fetch('/health')
      .then(async (res) => {
        if (!res.ok) throw new Error(`健康检查失败（${res.status}）`)
        return res.json()
      })
      .then((data) => {
        if (!alive) return
        setHealth(data)
        setError('')
        setLoading(false)
      })
      .catch((err) => {
        if (!alive) return
        setError(err.message || '无法连接后端服务')
        setLoading(false)
      })
    return () => {
      alive = false
    }
  }, [])

  // 部门按场景各自记忆；演示档必须带部门，本地没存过就默认第一个可选部门。
  useEffect(() => {
    if (!health) return
    const options = health.scenarios?.[scenario]?.allowed_depts || []
    setDepts((prev) => {
      let value = prev[scenario] ?? ''
      if (health.demo_mode) {
        if (!options.includes(value)) value = options[0] || ''
      } else if (value && !options.includes(value)) {
        value = ''
      }
      if (value === (prev[scenario] ?? '')) return prev
      const merged = { ...prev, [scenario]: value }
      localStorage.setItem(DEPTS_KEY, JSON.stringify(merged))
      return merged
    })
  }, [health, scenario])

  const setDept = (name, value) => {
    setDepts((prev) => {
      const merged = { ...prev, [name]: value }
      localStorage.setItem(DEPTS_KEY, JSON.stringify(merged))
      return merged
    })
  }

  const value = useMemo(() => {
    const meta = health?.scenarios?.[scenario] || {}
    return {
      health,
      loading,
      error,
      scenario,
      pathFor: (path) => path,
      dept: depts[scenario] || '',
      setDept: (value) => setDept(scenario, value),
      deptOptions: meta.allowed_depts || [],
      scenarioMeta: meta,
      demoMode: !!health?.demo_mode,
      llmConfigured: !!health?.llm?.configured,
    }
  }, [health, loading, error, scenario, depts])

  return <AppContext.Provider value={value}>{children}</AppContext.Provider>
}

export function useApp() {
  const ctx = useContext(AppContext)
  if (!ctx) throw new Error('useApp 必须在 AppProvider 内使用')
  return ctx
}
