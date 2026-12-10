import { parentPort } from 'node:worker_threads'
import { labelFile } from './label.ts'
import { featurize } from '../src/features.ts'

parentPort!.on('message', async (job: { id: number; text: string; lang: string }) => {
  try {
    const { tokens, labels, split } = await labelFile(job.text, job.lang)
    const f = featurize(job.text, tokens)
    parentPort!.postMessage({ id: job.id, ok: true, hashA: f.hashA, hashB: f.hashB, shape: f.shape, labels, split, count: f.count })
  } catch (e) {
    parentPort!.postMessage({ id: job.id, ok: false, error: String(e) })
  }
})
