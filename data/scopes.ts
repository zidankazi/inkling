// textmate scope stack -> label.
// comment/string win, unless we crossed back into code first (${}, <script>, ...).
// otherwise the innermost scope that matches a rule.

import { LABEL_ID } from '../src/labels.ts'

const BOUNDARY = /^(meta\.embedded|source\.|meta\.template\.expression|meta\.interpolation|meta\.string-contents\.interpolation|punctuation\.section\.embedded|punctuation\.definition\.template-expression|punctuation\.section\.interpolation|meta\.attribute\.directive)/

type Rule = [RegExp, number]

const L = LABEL_ID
const LEAF: Rule[] = [
  [/^constant\.numeric/, L.number],
  [/^constant\.character\.escape/, L.string],
  [/^(markup\.inline\.raw|markup\.fenced_code|markup\.raw|markup\.underline\.link)/, L.string],
  [/^(constant\.language|constant\.other|constant\.character|support\.constant|variable\.other\.constant|variable\.other\.enummember)/, L.constant],
  [/^keyword\.operator\.(new|expression|logical\.python|word|instanceof|typeof|delete|void|sizeof|alignof|wordlike|cast|in\b|is\b|and\b|or\b|not\b)/, L.keyword],
  [/^keyword\.operator/, L.operator],
  [/^keyword/, L.keyword],
  [/^storage\.type\.(primitive|built-in|numeric|string|boolean|byte|rune|error|uintptr|annotation)/, L.type],
  [/^storage/, L.keyword],
  [/^variable\.language/, L.keyword],
  [/^entity\.name\.tag/, L.tag],
  [/^(entity\.other\.attribute-name|support\.type\.property-name|meta\.property-name|variable\.css)/, L.property],
  [/^(entity\.name\.(type|class|struct|enum|interface|trait|union|namespace|module|impl)|entity\.other\.inherited-class|support\.type|support\.class|storage\.type\.class\.jsdoc)/, L.type],
  [/^(entity\.name\.function|support\.function|variable\.function|meta\.function-call\.generic|entity\.name\.method)/, L.function],
  [/^(markup\.heading|entity\.name\.section)/, L.keyword],
  [/^entity\.name\.selector/, L.tag],
]

const cache = new Map<string, number>()

// scopes are outermost first, same as shiki
export function classifyScopes(scopes: readonly string[]): number {
  const key = scopes.join(' ')
  const hit = cache.get(key)
  if (hit !== undefined) return hit
  let out = L.plain
  container: {
    for (let i = scopes.length - 1; i >= 0; i--) {
      const s = scopes[i]!
      if (BOUNDARY.test(s)) break
      if (s.startsWith('comment')) {
        out = L.comment
        break container
      }
      if (s.startsWith('string') && !s.startsWith('string.unquoted.heredoc')) {
        out = L.string
        break container
      }
    }
    for (let i = scopes.length - 1; i >= 0; i--) {
      const s = scopes[i]!
      if (s.startsWith('source.') || s.startsWith('text.')) break
      const rule = LEAF.find(([re]) => re.test(s))
      if (rule) {
        out = rule[1]
        break
      }
    }
  }
  cache.set(key, out)
  return out
}
