export const LABELS = [
  'plain',
  'comment',
  'string',
  'number',
  'keyword',
  'type',
  'function',
  'constant',
  'operator',
  'tag', // markup tags: <div>, </View>, CSS element selectors, YAML keys
  'property', // attribute / property names: href=, color:, @click
] as const

export type Label = (typeof LABELS)[number]
export const NUM_LABELS = LABELS.length
export const LABEL_ID = Object.fromEntries(LABELS.map((l, i) => [l, i])) as Record<Label, number>

// newlines / unlabeled tokens, skipped in the loss
export const IGNORE = 255
