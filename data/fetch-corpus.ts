// bare shallow clones with a blob size filter, read straight from the object
// store (nothing gets checked out). writes corpus/files.jsonl

import { execFileSync, spawnSync } from 'node:child_process'
import { existsSync, mkdirSync, createWriteStream } from 'node:fs'
import { createHash } from 'node:crypto'
import { basename, extname } from 'node:path'
import { REPOS, EXT_LANG, type Repo } from './repos.ts'

const ROOT = 'corpus'
const MAX_BYTES = 100_000
const MAX_FILES_PER_LANG = 250 // per repo
const MAX_BYTES_PER_LANG = 1_500_000 // per repo
const SKIP_DIR = /(^|\/)(node_modules|vendor|third_party|3rdparty|dist|build|out|\.git|__snapshots__|fixtures?\/.*\.min)\//
const SKIP_FILE = /(\.min\.|\.bundle\.|-lock\.|\.lock$|package-lock\.json$|\.d\.ts\.map$)/

function langOf(path: string, repo: Repo): string | undefined {
  const base = basename(path)
  if (EXT_LANG[base]) return EXT_LANG[base]
  const ext = extname(path).slice(1)
  if (ext === 'h' && repo.h) return repo.h
  return EXT_LANG[ext]
}

function clone(repo: Repo): string {
  const dir = `${ROOT}/repos/${repo.name.replace('/', '__')}.git`
  if (!existsSync(dir)) {
    console.log(`clone ${repo.name}`)
    execFileSync('git', ['clone', '--quiet', '--bare', '--depth=1', `--filter=blob:limit=${MAX_BYTES}`, `https://github.com/${repo.name}.git`, dir], {
      stdio: 'inherit',
      env: { ...process.env, GIT_TERMINAL_PROMPT: '0' },
    })
  }
  return dir
}

// no binaries, no minified files
function plausible(text: string): boolean {
  if (text.length < 40 || text.includes('\0')) return false
  let lineLen = 0
  for (let i = 0; i < text.length; i++) {
    if (text.charCodeAt(i) === 10) lineLen = 0
    else if (++lineLen > 1000) return false
  }
  return true
}

mkdirSync(`${ROOT}/repos`, { recursive: true })
const out = createWriteStream(`${ROOT}/files.jsonl`)
const seen = new Set<string>()
const totals: Record<string, { files: number; bytes: number }> = {}

for (const repo of REPOS) {
  let dir: string
  try {
    dir = clone(repo)
  } catch {
    console.warn(`!! failed to clone ${repo.name}, skipping`)
    continue
  }
  // "<mode> blob <sha> <size>\t<path>"
  const tree = execFileSync('git', ['-C', dir, 'ls-tree', '-r', '-l', 'HEAD'], { encoding: 'utf8', maxBuffer: 1 << 28 })
  const byLang = new Map<string, { sha: string; path: string }[]>()
  for (const line of tree.split('\n')) {
    const m = /^\d+ blob ([0-9a-f]+)\s+(\d+)\t(.+)$/.exec(line)
    if (!m) continue
    const [, sha, size, path] = m as unknown as [string, string, string, string]
    if (+size > MAX_BYTES || SKIP_DIR.test(path) || SKIP_FILE.test(path)) continue
    const lang = langOf(path, repo)
    if (!lang || (repo.only && lang !== repo.only)) continue
    if (!byLang.has(lang)) byLang.set(lang, [])
    byLang.get(lang)!.push({ sha, path })
  }

  for (const [lang, files] of byLang) {
    // sorting by sha = deterministic shuffle, so we don't just get src/a*
    files.sort((a, b) => a.sha.localeCompare(b.sha))
    const batch = spawnSync('git', ['-C', dir, 'cat-file', '--batch'], {
      input: files.map((f) => f.sha).join('\n') + '\n',
      maxBuffer: 1 << 30,
    }).stdout
    let off = 0
    let n = 0
    let bytes = 0
    for (const f of files) {
      const nl = batch.indexOf(10, off)
      const header = batch.subarray(off, nl).toString()
      const size = Number(header.split(' ')[2])
      const text = batch.subarray(nl + 1, nl + 1 + size).toString('utf8')
      off = nl + 1 + size + 1
      if (Number.isNaN(size)) break // missing object
      if (n >= MAX_FILES_PER_LANG || bytes >= MAX_BYTES_PER_LANG) continue
      if (!plausible(text)) continue
      const hash = createHash('sha1').update(text).digest('hex')
      if (seen.has(hash)) continue
      seen.add(hash)
      out.write(JSON.stringify({ repo: repo.name, split: repo.split, path: f.path, lang, text }) + '\n')
      n++
      bytes += text.length
    }
    const t = (totals[lang] ??= { files: 0, bytes: 0 })
    t.files += n
    t.bytes += bytes
  }
}
out.end()

console.log('\nlanguage        files      KB')
for (const [lang, t] of Object.entries(totals).sort((a, b) => b[1].bytes - a[1].bytes))
  console.log(`${lang.padEnd(14)} ${String(t.files).padStart(6)} ${String(Math.round(t.bytes / 1024)).padStart(7)}`)
