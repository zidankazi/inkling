// split per repo, not per file, so the test set can't be memorised identifiers

export type Split = 'train' | 'test'

export interface Repo {
  name: string
  split: Split
  h?: string // lang for .h files if not c
  only?: string // just this language, so the repo doesn't shift other languages' scores
}

export const REPOS: Repo[] = [
  // JavaScript
  { name: 'expressjs/express', split: 'train' },
  { name: 'chartjs/Chart.js', split: 'train' },
  { name: 'axios/axios', split: 'test' },
  // TypeScript / TSX
  { name: 'colinhacks/zod', split: 'train' },
  { name: 'vitejs/vite', split: 'train' },
  { name: 'pmndrs/react-three-fiber', split: 'train' },
  { name: 'shadcn-ui/taxonomy', split: 'train' },
  { name: 'pmndrs/zustand', split: 'test' },
  { name: 'sindresorhus/ky', split: 'test' },
  // Vue / Svelte
  { name: 'vueuse/vueuse', split: 'train' },
  { name: 'vuejs/docs', split: 'test' },
  { name: 'sveltejs/kit', split: 'train' },
  { name: 'sveltejs/svelte', split: 'test' },
  // Web
  { name: 'twbs/bootstrap', split: 'train' },
  { name: 'h5bp/html5-boilerplate', split: 'test' },
  // Python
  { name: 'pallets/flask', split: 'train' },
  { name: 'encode/httpx', split: 'train' },
  { name: 'psf/requests', split: 'train' },
  { name: 'pallets/click', split: 'test' },
  // Go
  { name: 'gin-gonic/gin', split: 'train' },
  { name: 'junegunn/fzf', split: 'train' },
  { name: 'spf13/cobra', split: 'test' },
  // Rust
  { name: 'BurntSushi/ripgrep', split: 'train' },
  { name: 'serde-rs/serde', split: 'train' },
  { name: 'tokio-rs/axum', split: 'test' },
  // C / C++
  { name: 'redis/redis', split: 'train' },
  { name: 'pgvector/pgvector', split: 'train' },
  { name: 'jqlang/jq', split: 'test' },
  { name: 'fmtlib/fmt', split: 'train', h: 'cpp' },
  { name: 'google/leveldb', split: 'test', h: 'cpp' },
  // JVM
  { name: 'apache/commons-lang', split: 'train' },
  { name: 'google/gson', split: 'test' },
  { name: 'JetBrains/Exposed', split: 'train' },
  { name: 'square/okhttp', split: 'test' },
  { name: 'typelevel/cats', split: 'train' },
  // .NET
  { name: 'JamesNK/Newtonsoft.Json', split: 'train' },
  { name: 'App-vNext/Polly', split: 'test' },
  // Swift
  { name: 'Alamofire/Alamofire', split: 'train' },
  { name: 'apple/swift-argument-parser', split: 'test' },
  // Ruby
  { name: 'jekyll/jekyll', split: 'train' },
  { name: 'sinatra/sinatra', split: 'test' },
  // PHP
  { name: 'guzzle/guzzle', split: 'train' },
  { name: 'slimphp/Slim', split: 'test' },
  // Shell
  { name: 'ohmyzsh/ohmyzsh', split: 'train' },
  { name: 'nvm-sh/nvm', split: 'test' },
  // Lua
  { name: 'folke/lazy.nvim', split: 'train' },
  { name: 'nvim-lualine/lualine.nvim', split: 'test' },
  // Misc
  { name: 'koalaman/shellcheck', split: 'train' },
  { name: 'tidyverse/dplyr', split: 'train' },
  // held out (UNSEEN_LANGS)
  { name: 'phoenixframework/phoenix', split: 'test' },
  { name: 'zigtools/zls', split: 'test' },
  { name: 'dart-lang/http', split: 'test' },
  { name: 'SDWebImage/SDWebImage', split: 'test', only: 'objective-c', h: 'objective-c' },
  { name: 'pester/Pester', split: 'test', only: 'powershell' },
  { name: 'ninenines/cowboy', split: 'test', only: 'erlang' },
  { name: 'JuliaData/DataFrames.jl', split: 'test', only: 'julia' },
  { name: 'nim-lang/nimble', split: 'test', only: 'nim' },
]

// never trained on, only evaluated
export const UNSEEN_LANGS = new Set(['elixir', 'zig', 'dart', 'objective-c', 'powershell', 'erlang', 'julia', 'nim'])

export const EXT_LANG: Record<string, string> = {
  js: 'javascript', mjs: 'javascript', cjs: 'javascript',
  jsx: 'jsx',
  ts: 'typescript', mts: 'typescript', cts: 'typescript',
  tsx: 'tsx',
  vue: 'vue', svelte: 'svelte',
  html: 'html', htm: 'html',
  css: 'css', scss: 'scss', less: 'less',
  py: 'python',
  go: 'go',
  rs: 'rust',
  c: 'c', h: 'c',
  cc: 'cpp', cpp: 'cpp', cxx: 'cpp', hpp: 'cpp', hh: 'cpp',
  java: 'java', kt: 'kotlin', kts: 'kotlin', scala: 'scala',
  cs: 'csharp',
  swift: 'swift',
  rb: 'ruby',
  php: 'php',
  sh: 'shellscript', bash: 'shellscript', zsh: 'shellscript',
  lua: 'lua',
  hs: 'haskell',
  r: 'r', R: 'r',
  sql: 'sql',
  ex: 'elixir', exs: 'elixir',
  zig: 'zig',
  dart: 'dart',
  m: 'objective-c',
  ps1: 'powershell', psm1: 'powershell',
  erl: 'erlang', hrl: 'erlang',
  jl: 'julia',
  nim: 'nim',
  md: 'markdown',
  json: 'json',
  yaml: 'yaml', yml: 'yaml',
  toml: 'toml',
  xml: 'xml',
  Dockerfile: 'docker',
  Makefile: 'make',
}
