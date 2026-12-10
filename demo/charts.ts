import results from '../bench/results.json' with { type: 'json' }
import { tokenize } from '../src/tokenizer.ts'
import { featurize } from '../src/features.ts'

const $ = (id: string) => document.getElementById(id)!

interface Bar {
  name: string
  value: number
  label: string
  mine?: boolean
}

const TERM: Record<string, string> = { Prism: 'prism', 'highlight.js': 'hljs', Shiki: 'shiki' }

function bars(id: string, rows: Bar[]) {
  const max = Math.max(...rows.map((r) => r.value))
  $(id).innerHTML = rows
    .map((r, k) => {
      const term = TERM[r.name]
      const name = term ? `<span class="term" data-term="${term}" tabindex="0">${r.name}</span>` : r.name
      return `<div class="row${r.mine ? ' mine' : ''}" style="--r:${k}"><span>${name}</span><span class="track"><i style="width:${(100 * r.value) / max}%"></i></span><span class="val">${r.label}</span></div>`
    })
    .join('')
}

const ms = (v: number) => (v < 1000 ? `${v} ms` : `${(v / 1000).toFixed(2)} s`)
const kb = (v: number) => `${(v / 1024).toFixed(1)} KB`
const pct = (v: number) => `${v.toFixed(1)}%`

// accuracy, on languages Inkling trained on
const acc = results.accuracy
bars('chart-accuracy', [
  { name: 'Inkling', value: acc.seen.inkling, label: pct(acc.seen.inkling), mine: true },
  { name: 'Prism', value: acc.seen.prism, label: pct(acc.seen.prism) },
  { name: 'highlight.js', value: acc.seen['highlight.js'], label: pct(acc.seen['highlight.js']) },
])
const seenCount = Object.values(acc.languages).filter((l) => !l.unseen).length
$('note-accuracy').textContent =
  `Token by token, on code from repositories none of these were tuned on. Averaged over ${seenCount} languages so the big ones don’t dominate. ` +
  `On languages Inkling never trained on, it drops to ${pct(acc.unseen.inkling)}, behind Prism (${pct(acc.unseen.prism)}) and highlight.js (${pct(acc.unseen['highlight.js'])}).`

// speed
const sp = results.speed.ms
bars(
  'chart-speed',
  [
    { name: 'Inkling', value: sp.inkling, label: ms(sp.inkling), mine: true },
    { name: 'highlight.js', value: sp['highlight.js'], label: ms(sp['highlight.js']) },
    { name: 'Prism', value: sp.prism, label: ms(sp.prism) },
    { name: 'Shiki', value: sp.shiki, label: ms(sp.shiki) },
  ],
)
$('note-speed').textContent =
  `TypeScript and JavaScript from unseen repositories, ${(results.speed.chars / 1e6).toFixed(0)} million characters, on an ${results.speed.machine}. ` +
  `Median of warmed runs. Without WebGPU, Inkling falls back to the CPU and takes about ${Math.round(sp['inkling (cpu)'] / 1000)} seconds.`

// size
const sz = results.size.bytes
const mine = sz.inkling + sz['inkling weights']
bars(
  'chart-size',
  [
    { name: 'Inkling', value: mine, label: kb(mine), mine: true },
    { name: 'Shiki', value: sz.shiki, label: kb(sz.shiki) },
    { name: 'highlight.js', value: sz['highlight.js'], label: kb(sz['highlight.js']) },
    { name: 'Prism', value: sz.prism, label: kb(sz.prism) },
  ],
)
$('note-size').textContent =
  `Minified and brotli compressed. The others are measured with 6 languages and grow with each one you add. Inkling stays the same size. ` +
  `Its code is ${kb(sz.inkling)}, the rest is weights.`

// per-language table, trained languages first
const NAMES: Record<string, string> = {
  javascript: 'JavaScript', typescript: 'TypeScript', tsx: 'TSX', python: 'Python', rust: 'Rust', go: 'Go', java: 'Java',
  kotlin: 'Kotlin', c: 'C', cpp: 'C++', csharp: 'C#', swift: 'Swift', ruby: 'Ruby', php: 'PHP', lua: 'Lua',
  shellscript: 'Shell', html: 'HTML', css: 'CSS', scss: 'SCSS', json: 'JSON', yaml: 'YAML', markdown: 'Markdown',
  elixir: 'Elixir', zig: 'Zig', dart: 'Dart', 'objective-c': 'Objective-C', powershell: 'PowerShell', erlang: 'Erlang', julia: 'Julia', nim: 'Nim',
}
const ENGINES = ['inkling', 'prism', 'highlight.js'] as const
const langs = Object.entries(acc.languages).sort(([a, x], [b, y]) => Number(x.unseen) - Number(y.unseen) || (NAMES[a] ?? a).localeCompare(NAMES[b] ?? b))
let html = ''
let shownUnseen = false
for (const [lang, r] of langs) {
  if (r.unseen && !shownUnseen) {
    html += `<tr class="group"><td colspan="4">Not in Inkling’s training</td></tr>`
    shownUnseen = true
  }
  const vals = ENGINES.map((e) => r[e] as number | null)
  const best = Math.max(...vals.filter((v): v is number => v !== null))
  html += `<tr><td>${NAMES[lang] ?? lang}</td>${vals.map((v) => (v === null ? '<td class="na">n/a</td>' : `<td${v === best ? ' class="best"' : ''}>${v.toFixed(1)}</td>`)).join('')}</tr>`
}
$('langs').querySelector('tbody')!.innerHTML = html

// the same numbers as a dot plot: one row per language, best inkling score first
{
  const LO = 30
  const x = (v: number) => `${(100 * (v - LO)) / (100 - LO)}%`
  const ticks = [40, 60, 80, 100]
  const rows = [...langs].sort(([, a], [, b]) => Number(a.unseen) - Number(b.unseen) || b.inkling - a.inkling)
  let out = `<div class="axis"><span></span><span class="track">${ticks.map((t) => `<b style="left:${x(t)}">${t}%</b>`).join('')}</span><span></span></div>`
  let group = false
  let k = 0
  for (const [lang, r] of rows) {
    if (r.unseen && !group) {
      out += `<div class="group">Not in Inkling’s training</div>`
      group = true
    }
    const vals = ENGINES.map((e) => r[e] as number | null)
    const have = vals.filter((v): v is number => v !== null)
    const lo = Math.min(...have)
    const hi = Math.max(...have)
    const tip = ENGINES.map((e, i) => `${e === 'inkling' ? 'Inkling' : e === 'prism' ? 'Prism' : 'highlight.js'} ${vals[i] === null ? 'n/a' : vals[i]!.toFixed(1)}`).join(' · ')
    out +=
      `<div class="row" data-tip="${tip}" style="--r:${k++}"><span class="name">${NAMES[lang] ?? lang}</span><span class="track">` +
      ticks.map((t) => `<s style="left:${x(t)}"></s>`).join('') +
      `<u style="left:${x(lo)};width:calc(${x(hi)} - ${x(lo)})"></u>` +
      // inkling last so it sits on top
      [2, 1, 0]
        .filter((i) => vals[i] !== null)
        .map((i) => `<i class="dot ${['ink', 'prism', 'hljs'][i]}" style="left:${x(vals[i]!)}"></i>`)
        .join('') +
      `</span><span class="val">${r.inkling.toFixed(1)}</span></div>`
  }
  const dots = $('dots')
  dots.innerHTML = out + `<div class="tip"></div>`
  // all three scores for the row under the pointer
  const tipEl = dots.querySelector<HTMLElement>('.tip')!
  dots.addEventListener('pointerover', (e) => {
    const row = (e.target as HTMLElement).closest<HTMLElement>('.row')
    if (!row) return
    const ink = row.querySelector('.dot.ink')!.getBoundingClientRect()
    const box = dots.getBoundingClientRect()
    tipEl.textContent = row.dataset.tip!
    const w = tipEl.offsetWidth
    const left = Math.min(Math.max(0, ink.left + ink.width / 2 - box.left - w / 2), box.width - w)
    tipEl.style.transform = `translate(${left}px, ${ink.top - box.top - 30}px)`
    // appear in place, then slide between rows
    if (!tipEl.classList.contains('on')) void tipEl.offsetWidth
    tipEl.classList.add('on')
  })
  dots.addEventListener('pointerleave', () => tipEl.classList.remove('on'))
  const btn = $('show-table')
  btn.addEventListener('click', () => {
    const wrap = $('langs-wrap')
    const open = wrap.classList.toggle('open')
    wrap.inert = !open
    btn.setAttribute('aria-expanded', String(open))
    btn.textContent = open ? 'Hide the numbers' : 'Show the numbers'
  })
}

// one line as the model sees it, computed for real
{
  const s = 'name = user.getName()'
  const t = tokenize(s)
  const f = featurize(s, t, results.size.hash_buckets)
  const cols = Array.from({ length: t.count }, (_, k) => k)
  const pick = cols.find((k) => s.slice(t.start[k], t.end[k]) === 'getName')!
  const cell = (k: number, v: string | number) => `<span class="${k === pick ? 'on' : ''}">${v}</span>`
  const row = (label: string, v: (k: number) => string | number) =>
    `<span class="label">${label}</span>` + cols.map((k) => cell(k, v(k))).join('')
  const fig = $('tokens')
  fig.style.setProperty('--cols', String(t.count))
  fig.innerHTML =
    `<div class="grid">` +
    row('', (k) => `<code>${s.slice(t.start[k], t.end[k])}</code>`) +
    row('table A', (k) => f.hashA[k]!) +
    row('table B', (k) => f.hashB[k]!) +
    row('shape', (k) => f.shape[k]!) +
    `</div><figcaption class="muted">Computed in your browser just now.</figcaption>`
  $('hash-a').textContent = String(f.hashA[pick])
  $('hash-b').textContent = String(f.hashB[pick])
}

// how the weights shrank. measured with train/quant.py on the held-out repos
{
  const steps = [
    { name: 'First version', detail: '2,048 rows, 16 bit', kb: 307.8, acc: 89.1 },
    { name: 'Fewer rows', detail: '512', kb: 139.3, acc: 88.7 },
    { name: '8 bit', detail: 'one scale per row', kb: 79.3, acc: 88.7 },
    { name: '8 bit', detail: 'one scale per table', kb: 69.2, acc: 88.6 },
    { name: '4 bit', detail: 'trained with rounding', kb: 28.8, acc: 88.6 },
  ]
  const max = steps[0]!.kb
  $('shrink').innerHTML =
    `<div class="head"><span></span><span></span><span>Size</span><span>Accuracy</span></div>` +
    steps
      .map(
        (s, i) =>
          `<div class="row${i === steps.length - 1 ? ' mine' : ''}" style="--r:${i}">` +
          `<span class="name">${s.name} <span class="muted">${s.detail}</span></span>` +
          `<span class="track"><i style="width:${(100 * s.kb) / max}%"></i></span>` +
          `<span class="val">${Math.round(s.kb)} KB</span><span class="val">${s.acc.toFixed(1)}%</span></div>`,
      )
      .join('') +
    `<figcaption class="muted">Weights only, brotli compressed. Accuracy is over every token in the held-out repositories, pooled.</figcaption>`
}

// how far the middle token can see after each layer
{
  const N = 33
  const mid = (N - 1) / 2
  let html = ''
  for (const layer of [1, 2, 3, 4, 5]) {
    const reach = 2 ** layer - 1
    let dots = ''
    for (let k = 0; k < N; k++) {
      const d = Math.abs(k - mid)
      dots += `<i class="${d === 0 ? 'me' : d <= reach ? 'seen' : 'off'}" style="--d:${(layer - 1) * 6 + d}"></i>`
    }
    html += `<div class="layer"><span class="row-dots">${dots}</span><span class="muted">layer ${layer}, ${reach} each side</span></div>`
  }
  $('reach').innerHTML =
    html + `<figcaption class="muted">The middle token, and what it can see after each of the first 5 layers. Three more layers take it to 255.</figcaption>`
}
