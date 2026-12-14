import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// 构建产物直接落进 Python 包目录：Docker 与 wheel 都只拷贝 src/，
// 前端单独放一个 dist 目录反而要多一条 COPY，部署时容易漏。
export default defineConfig({
  plugins: [react()],
  build: {
    outDir: '../src/kbase/web/app',
    emptyOutDir: true,
  },
  server: {
    port: 5173,
    proxy: {
      '/health': 'http://127.0.0.1:8000',
      '/query': 'http://127.0.0.1:8000',
      '/kb/docs': 'http://127.0.0.1:8000',
      '/api': 'http://127.0.0.1:8000',
    },
  },
})
