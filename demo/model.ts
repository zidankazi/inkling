import { createInkling } from '../src/index.ts'

// one model for the demo and the figures. the first run compiles the gpu
// pipelines, so it happens here and stays out of anyone's timing
export const inkling = createInkling().then(async (ink) => {
  await ink.tokens('warm up')
  return ink
})
