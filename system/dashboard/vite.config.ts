import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  build: { chunkSizeWarningLimit: 1500 },
  server: {
    // fixed address so http://127.0.0.1:5173 (used by start_all.bat) always matches
    host: '127.0.0.1',
    port: 5173,
    strictPort: true,
    proxy: {
      '/ws': { target: 'ws://127.0.0.1:8765', ws: true },
      '/ps': { target: 'ws://127.0.0.1:8765', ws: true },
      '/stream': 'http://127.0.0.1:8765',
      '/frames': 'http://127.0.0.1:8765',
      '/evidence': 'http://127.0.0.1:8765',
      '/api': 'http://127.0.0.1:8765',
    },
  },
})
