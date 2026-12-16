import { defineConfig } from 'vite'

// the demo lives at zidankazi.com/inkling/, so everything is built under /inkling/.
// the sidebar comes from the main site at /shared; set SITE to use a local copy of it
const shared = { '/shared': { target: process.env.SITE ?? 'https://www.zidankazi.com', changeOrigin: true } }

export default defineConfig({
  root: 'demo',
  base: '/inkling/',
  server: { fs: { allow: ['..'] }, proxy: shared },
  preview: { proxy: shared },
  build: { outDir: '../dist/inkling', emptyOutDir: true, target: 'es2022' },
})
