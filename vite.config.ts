import { defineConfig } from 'vite'

// the demo lives at zidankazi.com/inkling/, so everything is built under /inkling/
export default defineConfig({
  root: 'demo',
  base: '/inkling/',
  server: { fs: { allow: ['..'] } },
  build: { outDir: '../dist/inkling', emptyOutDir: true, target: 'es2022' },
})
