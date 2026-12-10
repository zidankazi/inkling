// hover cards for names the page assumes you know. anything with
// data-term="key" gets one, including rows the charts add later.

const TERMS: Record<string, { name: string; body: string; href: string; site: string }> = {
  shiki: {
    name: 'Shiki',
    body: 'Highlights code with TextMate grammars, the same ones VS Code uses, so it matches what you see in your editor. It’s the most accurate of these, and the teacher Inkling learned from.',
    href: 'https://shiki.style',
    site: 'shiki.style',
  },
  prism: {
    name: 'Prism',
    body: 'A small, fast highlighter built on hand-written regular expressions for each language. Common on blogs and documentation sites.',
    href: 'https://prismjs.com',
    site: 'prismjs.com',
  },
  hljs: {
    name: 'highlight.js',
    body: 'One of the oldest and most widely used highlighters, with hand-written grammars for nearly 200 languages. It can also guess the language on its own.',
    href: 'https://highlightjs.org',
    site: 'highlightjs.org',
  },
  textmate: {
    name: 'TextMate grammars',
    body: 'A format for describing a language as a set of regular expressions. It started in the TextMate editor on the Mac, and VS Code and most other editors still use it for syntax colors.',
    href: 'https://macromates.com/manual/en/language_grammars',
    site: 'macromates.com',
  },
  webgpu: {
    name: 'WebGPU',
    body: 'The browser’s newer way to run code on the graphics card. Inkling uses it to label every token at once, and falls back to the CPU where it isn’t available.',
    href: 'https://developer.mozilla.org/en-US/docs/Web/API/WebGPU_API',
    site: 'developer.mozilla.org',
  },
}

const card = document.createElement('div')
card.className = 'card'
card.setAttribute('role', 'tooltip')
card.hidden = true
document.body.append(card)

let anchor: HTMLElement | null = null
let hideTimer = 0

function show(el: HTMLElement) {
  const t = TERMS[el.dataset.term!]
  if (!t) return
  clearTimeout(hideTimer)
  if (anchor === el && !card.hidden) return
  anchor = el
  card.innerHTML = `<strong>${t.name}</strong><p>${t.body}</p><a href="${t.href}" target="_blank" rel="noopener noreferrer">${t.site} ↗</a>`
  card.hidden = false
  const r = el.getBoundingClientRect()
  const w = card.offsetWidth
  const left = Math.min(Math.max(12, r.left), innerWidth - w - 12)
  const below = r.bottom + 8 + card.offsetHeight < innerHeight
  card.style.left = `${left + scrollX}px`
  card.style.top = `${(below ? r.bottom + 8 : r.top - card.offsetHeight - 8) + scrollY}px`
  card.classList.add('on')
}

function hide(now = false) {
  clearTimeout(hideTimer)
  const go = () => {
    card.classList.remove('on')
    card.hidden = true
    anchor = null
  }
  if (now) go()
  // a short delay so you can move the pointer onto the card and click its link
  else hideTimer = window.setTimeout(go, 160)
}

const termOf = (e: Event) => (e.target as HTMLElement).closest?.<HTMLElement>('[data-term]') ?? null

document.addEventListener('pointerover', (e) => {
  if ((e as PointerEvent).pointerType === 'touch') return
  const el = termOf(e)
  if (el) show(el)
  else if (!card.contains(e.target as Node)) hide()
  else clearTimeout(hideTimer)
})
document.addEventListener('focusin', (e) => {
  const el = termOf(e)
  if (el) show(el)
})
document.addEventListener('focusout', (e) => {
  if (termOf(e)) hide()
})
// on touch screens a tap opens it, and a tap anywhere else closes it
document.addEventListener('click', (e) => {
  const el = termOf(e)
  if (el && el.tagName !== 'A') show(el)
  else if (!card.contains(e.target as Node)) hide(true)
})
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') hide(true)
})
addEventListener('scroll', () => hide(true), { passive: true })
