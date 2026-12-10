// small bits of motion. everything here is decoration: with reduced motion,
// or before this runs, the page shows its final state

export const calm = matchMedia('(prefers-reduced-motion: reduce)').matches
if (!calm) document.documentElement.classList.add('motion')

const ease = (t: number) => 1 - (1 - t) ** 5

// numbers in a chart count up alongside their bars
function countUp(el: HTMLElement, delay: number) {
  const text = el.textContent ?? ''
  const m = /^([\d.,]+)(.*)$/.exec(text)
  if (!m) return
  const to = parseFloat(m[1]!.replace(/,/g, ''))
  const places = m[1]!.split('.')[1]?.length ?? 0
  const fmt = (v: number) => v.toFixed(places) + m[2]
  el.textContent = fmt(0)
  const start = performance.now() + delay
  const step = (now: number) => {
    const t = Math.min(1, Math.max(0, (now - start) / 900))
    el.textContent = t === 1 ? text : fmt(to * ease(t))
    if (t < 1) requestAnimationFrame(step)
  }
  requestAnimationFrame(step)
}

// figures play once, the first time they're mostly on screen
if (!calm) {
  const seen = new IntersectionObserver(
    (entries) => {
      for (const e of entries) {
        if (!e.isIntersecting) continue
        seen.unobserve(e.target)
        e.target.classList.add('in')
        // once it's built, hover effects shouldn't wait on the entrance delays
        setTimeout(() => e.target.classList.add('settled'), 1500)
        e.target.querySelectorAll<HTMLElement>('.val').forEach((v) => {
          const row = v.closest<HTMLElement>('.row')
          if (row && !row.closest('#dots')) countUp(v, 60 * Number(row.style.getPropertyValue('--r') || 0))
        })
      }
    },
    { threshold: 0.35 },
  )
  for (const id of ['chart-accuracy', 'chart-speed', 'chart-size', 'dots', 'shrink', 'reach']) {
    const el = document.getElementById(id)
    if (el) seen.observe(el)
  }
}

// one line under the selected tab that slides to the next one
export function glide(tabs: HTMLElement) {
  const host = tabs.closest<HTMLElement>('.bar') ?? tabs
  host.classList.add('glide-host')
  const line = document.createElement('i')
  line.className = 'glide'
  line.setAttribute('aria-hidden', 'true')
  host.append(line)
  const place = () => {
    const b = tabs.querySelector<HTMLElement>('[aria-selected="true"]')
    line.style.opacity = b ? '1' : '0'
    if (!b) return
    const h = host.getBoundingClientRect()
    const r = b.getBoundingClientRect()
    const t = tabs.getBoundingClientRect()
    // only the part of the tab that's scrolled into view
    const left = Math.max(r.left, t.left)
    const width = Math.min(r.right, t.right) - left
    line.style.opacity = width > 0 ? '1' : '0'
    line.style.width = `${Math.max(0, width)}px`
    line.style.transform = `translateX(${left - h.left}px)`
  }
  place()
  // no slide on the first placement, or when fonts swap in
  requestAnimationFrame(() => line.classList.add('ready'))
  new MutationObserver(place).observe(tabs, { subtree: true, attributeFilter: ['aria-selected'] })
  addEventListener('resize', place)
  // follow a sideways scroll exactly, without the slide
  tabs.addEventListener(
    'scroll',
    () => {
      line.classList.remove('ready')
      place()
      requestAnimationFrame(() => line.classList.add('ready'))
    },
    { passive: true },
  )
  document.fonts?.ready.then(place)
}

// restart a one-off css animation on el by toggling cls
export function replay(el: HTMLElement, cls: string, ms: number) {
  if (calm) return
  el.classList.remove(cls)
  void el.offsetWidth
  el.classList.add(cls)
  clearTimeout(Number(el.dataset[cls] ?? 0))
  el.dataset[cls] = String(setTimeout(() => el.classList.remove(cls), ms))
}
