// node data/peek.ts <lang> [file]   (or stdin)
import { readFileSync } from 'node:fs'
import { labelFile } from './label.ts'
import { LABELS, IGNORE } from '../src/labels.ts'

const [lang = 'ts', file] = process.argv.slice(2)
const code = readFileSync(file ?? 0, 'utf8')
const { tokens, labels, split } = await labelFile(code, lang)
const rows: string[] = []
for (let i = 0; i < tokens.count; i++) {
  const l = labels[i]!
  if (l === IGNORE) continue
  rows.push(`${JSON.stringify(code.slice(tokens.start[i], tokens.end[i])).padEnd(24)} ${LABELS[l]}`)
}
console.log(rows.join('\n'))
console.log(`tokens=${tokens.count} split=${split}`)
