// node data/scopes-dump.ts <lang> < file
import { readFileSync } from 'node:fs'
import { getHighlighter } from './label.ts'
const lang = process.argv[2] ?? 'ts'
const h = await getHighlighter([lang])
const code = readFileSync(0, 'utf8')
for (const line of h.codeToTokens(code, { lang: lang as never, theme: 'min-light', includeExplanation: 'scopeName' }).tokens)
  for (const t of line) for (const e of t.explanation ?? []) console.log(JSON.stringify(e.content).padEnd(14), e.scopes.map((s) => s.scopeName).join(' '))
