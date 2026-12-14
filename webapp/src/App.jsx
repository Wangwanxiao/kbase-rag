import { Route, Routes } from 'react-router-dom'
import { AppProvider, useApp } from './store.jsx'
import { BootScreen, ErrorScreen, Layout, ToastProvider } from './components.jsx'
import Home from './pages/Home.jsx'
import Chat from './pages/Chat.jsx'
import Kb from './pages/Kb.jsx'
import Manage from './pages/Manage.jsx'
import Badcases from './pages/Badcases.jsx'

function Shell() {
  const { health, loading, error } = useApp()
  if (loading) return <BootScreen />
  if (error || !health) return <ErrorScreen message={error} />
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route path="/" element={<Home />} />
        <Route path="/chat" element={<Chat />} />
        <Route path="/kb" element={<Kb />} />
        <Route path="/manage" element={<Manage />} />
        <Route path="/badcases" element={<Badcases />} />
        <Route path="*" element={<Home />} />
      </Route>
    </Routes>
  )
}

export default function App() {
  return (
    <ToastProvider>
      <AppProvider>
        <Shell />
      </AppProvider>
    </ToastProvider>
  )
}
