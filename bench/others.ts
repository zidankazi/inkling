// highlight.js and prism, mapped onto our labels so they can be scored the
// same way as inkling. the class mappings are my best reading of each library;
// anything not listed counts as plain.

import hljs from 'highlight.js'
import Prism from 'prismjs'
import loadLanguages from 'prismjs/components/index.js'
import { LABEL_ID as L } from '../src/labels.ts'

// shiki id -> [highlight.js, prism], null where the library has no grammar
export const LANGS: Record<string, [string | null, string | null]> = {
  typescript: ['typescript', 'typescript'],
  javascript: ['javascript', 'javascript'],
  tsx: ['typescript', 'tsx'],
  python: ['python', 'python'],
  rust: ['rust', 'rust'],
  go: ['go', 'go'],
  java: ['java', 'java'],
  kotlin: ['kotlin', 'kotlin'],
  c: ['c', 'c'],
  cpp: ['cpp', 'cpp'],
  csharp: ['csharp', 'csharp'],
  swift: ['swift', 'swift'],
  ruby: ['ruby', 'ruby'],
  php: ['php', 'php'],
  lua: ['lua', 'lua'],
  shellscript: ['bash', 'bash'],
  html: ['xml', 'markup'],
  css: ['css', 'css'],
  scss: ['scss', 'scss'],
  json: ['json', 'json'],
  yaml: ['yaml', 'yaml'],
  markdown: ['markdown', 'markdown'],
  sql: ['sql', 'sql'],
  dart: ['dart', 'dart'],
  elixir: ['elixir', 'elixir'],
  zig: [null, 'zig'],
  'objective-c': ['objectivec', 'objectivec'],
  powershell: ['powershell', 'powershell'],
  erlang: ['erlang', 'erlang'],
  julia: ['julia', 'julia'],
  nim: ['nim', 'nim'],
}

loadLanguages([...new Set(Object.values(LANGS).flatMap(([, p]) => (p ? [p] : [])))])

const HLJS: Record<string, number> = {
  comment: L.comment,
  quote: L.comment,
  doctag: L.comment,
  string: L.string,
  regexp: L.string,
  'char.escape': L.string,
  code: L.string,
  link: L.string,
  number: L.number,
  keyword: L.keyword,
  meta: L.keyword,
  section: L.keyword,
  'selector-tag': L.tag,
  'selector-pseudo': L.tag,
  literal: L.constant,
  symbol: L.constant,
  'variable.constant': L.constant,
  'variable.language': L.keyword,
  type: L.type,
  'title.class': L.type,
  'title.class.inherited': L.type,
  built_in: L.function,
  'title.function': L.function,
  'title.function.invoke': L.function,
  operator: L.operator,
  name: L.tag,
  attr: L.property,
  attribute: L.property,
  'selector-class': L.property,
  'selector-id': L.property,
  'selector-attr': L.property,
  bullet: L.keyword,
  subst: L.plain, // interpolation inside a string is code again
}

const PRISM: Record<string, number> = {
  comment: L.comment,
  prolog: L.comment,
  doctype: L.comment,
  cdata: L.comment,
  string: L.string,
  char: L.string,
  regex: L.string,
  'template-string': L.string,
  'attr-value': L.string,
  url: L.string,
  number: L.number,
  keyword: L.keyword,
  important: L.keyword,
  atrule: L.keyword,
  rule: L.keyword,
  title: L.keyword,
  boolean: L.constant,
  constant: L.constant,
  symbol: L.constant,
  function: L.function,
  'function-variable': L.function,
  'class-name': L.type,
  builtin: L.type,
  operator: L.operator,
  tag: L.tag,
  selector: L.tag,
  'attr-name': L.property,
  property: L.property,
  key: L.property,
  interpolation: L.plain,
  punctuation: L.plain,
}

const ENTITY: Record<string, string> = { amp: '&', lt: '<', gt: '>', quot: '"', '#x27': "'", '#39': "'" }

/** per-character labels from highlight.js's html output */
export function hljsChars(code: string, lang: string): Uint8Array {
  const html = hljs.highlight(code, { language: lang, ignoreIllegals: true }).value
  const out = new Uint8Array(code.length)
  const stack: number[] = [L.plain]
  let pos = 0
  const re = /<span class="([^"]*)">|<\/span>|&([#\w]+);|[^<&]+/g
  for (let m; (m = re.exec(html)); ) {
    if (m[1] !== undefined) {
      // "hljs-title function_" -> "title.function"
      const scope = m[1].split(' ').map((c) => c.replace(/^hljs-/, '').replace(/_+$/, '')).join('.')
      const parent = stack[stack.length - 1]!
      const own = HLJS[scope] ?? HLJS[scope.split('.')[0]!]
      // strings and comments win over whatever is nested inside them, except interpolation
      stack.push(scope === 'subst' ? L.plain : parent === L.string || parent === L.comment ? parent : (own ?? parent))
    } else if (m[0] === '</span>') stack.pop()
    else {
      const text = m[2] !== undefined ? (ENTITY[m[2]] ?? '') : m[0]
      out.fill(stack[stack.length - 1]!, pos, pos + text.length)
      pos += text.length
    }
  }
  return out
}

type PToken = string | Prism.Token | (string | Prism.Token)[]

/** per-character labels from prism's token tree */
export function prismChars(code: string, lang: string): Uint8Array {
  const out = new Uint8Array(code.length)
  let pos = 0
  const walk = (t: PToken, inherited: number) => {
    if (typeof t === 'string') {
      out.fill(inherited, pos, pos + t.length)
      pos += t.length
    } else if (Array.isArray(t)) t.forEach((x) => walk(x, inherited))
    else {
      const names = [t.type, ...(Array.isArray(t.alias) ? t.alias : t.alias ? [t.alias] : [])]
      const own = names.map((n) => PRISM[n]).find((x) => x !== undefined)
      const label = t.type === 'interpolation' ? L.plain : inherited === L.string || inherited === L.comment ? inherited : (own ?? inherited)
      walk(t.content as PToken, label)
    }
  }
  walk(Prism.tokenize(code, Prism.languages[lang]!), L.plain)
  return out
}

export const highlightHljs = (code: string, lang: string) => hljs.highlight(code, { language: lang, ignoreIllegals: true }).value
export const highlightPrism = (code: string, lang: string) => Prism.highlight(code, Prism.languages[lang]!, lang)
