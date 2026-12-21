import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  // Fonts inlined as data: URLs would be blocked by the Content-Security-Policy.
  build: { assetsInlineLimit: 0 },
  // `/s/<token>` is a page of the app, `/s/<token>/<file>` is a file from the server.
  server: { proxy: { '/api': 'http://localhost:8080', '^/s/[^/]+/.+': 'http://localhost:8080' } },
})
