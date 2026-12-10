// contents in the left margin on wide screens. shows up once you're past the
// demo, and a marker follows the section you're reading

const heads = [...document.querySelectorAll<HTMLElement>('main h2[id]')]
const nav = document.createElement('nav')
nav.className = 'toc'
nav.setAttribute('aria-label', 'Contents')
const mark = document.createElement('i')
mark.setAttribute('aria-hidden', 'true')
const list = document.createElement('ul')
const links = heads.map((h) => {
  const li = document.createElement('li')
  const a = document.createElement('a')
  a.href = `#${h.id}`
  a.textContent = h.childNodes[0]!.textContent!.trim()
  li.append(a)
  list.append(li)
  return a
})
nav.append(mark, list)
document.body.append(nav)

let current = -1
function update() {
  nav.classList.toggle('on', heads[0]!.getBoundingClientRect().top < innerHeight * 0.6)
  let i = 0
  for (const [k, h] of heads.entries()) if (h.getBoundingClientRect().top < innerHeight * 0.35) i = k
  if (i === current) return
  current = i
  links.forEach((a, k) => (k === i ? a.setAttribute('aria-current', 'location') : a.removeAttribute('aria-current')))
  const a = links[i]!
  mark.style.transform = `translateY(${a.offsetTop}px)`
  mark.style.height = `${a.offsetHeight}px`
}

let queued = false
addEventListener(
  'scroll',
  () => {
    if (queued) return
    queued = true
    requestAnimationFrame(() => {
      queued = false
      update()
    })
  },
  { passive: true },
)
addEventListener('resize', () => {
  current = -1
  update()
})
document.fonts?.ready.then(() => {
  current = -1
  update()
})
update()
