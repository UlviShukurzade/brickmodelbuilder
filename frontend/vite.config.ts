import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// The Python backend serves the API on :8000; in dev, Vite proxies /api to it.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: { '/api': 'http://127.0.0.1:8000' },
  },
})
