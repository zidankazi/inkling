# Inkling

Inkling highlights code without being told what language it is. A 29 KB model
reads the code and labels each token as a keyword, string, comment and so on.
It doesn't know what language it's looking at. It just has an inkling (see what
I did there 😏)

Demo and write-up: [zidankazi.com/inkling](https://www.zidankazi.com/inkling/)

```js
import { parse } from './src/index.ts'

const spans = await parse('const answer = 42 // hi')
// [
//   { type: 'keyword', start: 0, end: 5 },
//   { type: 'constant', start: 6, end: 12 },
//   { type: 'operator', start: 13, end: 14 },
//   { type: 'number', start: 15, end: 17 },
//   { type: 'comment', start: 18, end: 23 },
// ]
```

`parse` takes a string and returns spans. Offsets are JavaScript string
indices, and plain tokens are left out. It runs on WebGPU when it can and falls
back to the CPU when it can't. For per-token labels, or to choose the device,
use `createInkling()`. It isn't on npm yet.

I started this after seeing Shu Ding's
[gpu-lexer](https://github.com/vercel-labs/gpu-lexer) and wanted to build one
myself, from the tokenizer up.

## How it works

Every label in the training data came from [Shiki](https://shiki.style), which
highlights code with the same TextMate grammars VS Code uses. I had Shiki
highlight about 13,000 files from 52 open source repositories, turned its scope
names into 11 labels, and trained the model to give the same answers. That's
9 million tokens, and training takes about 10 minutes on a MacBook.

The CPU splits the text into words, numbers, single symbols and newlines.
Spaces aren't tokens. They become a flag on whatever comes next. Each token
then becomes three numbers: two hashes of its text, each picking a row in its
own table of 512, and a shape that records its case, length, whether a space
comes before it and whether it starts a line. The model never sees the letters.

The GPU runs 8 layers. Each one looks at a token and the two tokens next to it,
and "next to" stretches with each layer: 1 token away, then 2, then 4, up to
128. After all 8, each token can see 255 tokens in either direction. Halfway
up, the model averages every token in the file and mixes that back in, which is
how it works out what kind of file it's reading. A last layer picks one of the
11 labels for every token at once.

There's no attention and no recurrence. Each layer runs as one kernel with one
thread per token: it fetches its two neighbors once, does the whole layer
without touching memory, and writes the result.

Labels: `plain comment string number keyword type function constant operator
tag property`. `tag` and `property` are there because so much real code is
HTML, JSX, Vue and CSS, and `<div class="x">` didn't fit anywhere else.

## Accuracy

Every accuracy here is measured against Shiki, so it tells you how often
Inkling picks the same label Shiki does, not whether either one is right. The
test files come from different repositories than the training files, so a
project's names and boilerplate can't carry over.

Averaged over the 21 languages it trained on, token accuracy is 92.9% for Inkling,
Prism 83.2% and highlight.js 83.1%. Markdown is Inkling's weakest, at 73.6%.

Eight languages never appear in training at all:

| never trained on | Inkling | Prism | highlight.js |
|---|---|---|---|
| Dart | 92.6% | 95.9% | 91.9% |
| Zig | 88.3% | 96.6% | n/a |
| Nim | 85.3% | 92.2% | 79.8% |
| Julia | 83.3% | 88.1% | 79.6% |
| Objective-C | 76.5% | 84.9% | 83.5% |
| Erlang | 71.3% | 91.4% | 84.4% |
| PowerShell | 70.4% | 87.5% | 82.5% |
| Elixir | 69.9% | 83.9% | 79.0% |

It holds up on languages that look like ones it knows and struggles on ones
that don't. Objective-C is mostly C, but it reads `#import` lines as comments,
like `#` in Python and shell. Erlang starts comments with `%`, which almost
nothing it trained on does, so they come out as code. Prism and highlight.js
lose points too whenever they color something differently from Shiki, and I
chose how each library's class names map onto the 11 labels, so a different
mapping would move the numbers.

OCaml is left out. Shiki's OCaml grammar borrows scopes from other languages to
get the colors it wants (`open` is tagged as a regex, `false` as a CSS
attribute), so turning its scopes into labels gives nonsense.

Inkling will get things wrong, and it can be confidently wrong about ambiguous
syntax. That's fine for colors on a screen. If you need a parser, use a parser.

## Speed

5 million characters of TypeScript and JavaScript from repositories it never
saw, on an Apple M4 (WebGPU through Dawn in Node, warmed up, median of 5):

| | time |
|---|---|
| Inkling, WebGPU | 278 ms |
| highlight.js | 736 ms |
| Prism | 1.43 s |
| Shiki | 5.05 s |
| Inkling, CPU | about 52 s |

About 130 ms of Inkling's time is the tokenizer, which still runs on the CPU.

## Size

The model has about 80k parameters, stored at 4 bits with one scale per table.
That's 49 KB, or 29 KB with brotli, plus 5.7 KB of code. Prism and highlight.js
are smaller with 6 languages, but they grow with every language you add, and
Inkling doesn't.

It started at 308 KB of weights. Shrinking the hash tables from 2,048 rows to
512 cost almost nothing, and fewer channels cost more, so the tables shrank and
the channels stayed. Two ideas from Shu Ding's
[notes on gpu-lexer](https://github.com/vercel-labs/gpu-lexer/blob/main/architecture.md)
got it to 4 bits without losing accuracy: brotli cares how many different
values show up, so one scale per table compresses better than one per row, and
training with the weights already rounded lets the model learn around the
rounding.

| | held-out repos | Elixir, Zig, Dart | brotli |
|---|---|---|---|
| float | 88.7% | 81.7% | n/a |
| 8 bit, rounded after training | 88.6% | 81.8% | 69 KB |
| 4 bit, rounded after training | 86.8% | 80.2% | 29 KB |
| 4 bit, trained rounded | 88.6% | 82.0% | 29 KB |
| 3 bit, trained rounded | 87.8% | 81.3% | 18 KB |

These count every token in the test files together, so they don't match the
per-language averages above. `train/sweep.sh` reruns the size sweep and
`train/quant.py` scores any bit width without retraining.

## Development

```sh
pnpm install
pnpm test
pnpm dev           # the demo
```

To rebuild the model from scratch:

```sh
pnpm corpus        # shallow clones the repos in data/repos.ts into corpus/
pnpm dataset       # labels everything with shiki, about a minute
cd train
uv run train.py    # about 10 min on an M-series mac, writes build/model/
uv run train.py --init model --qat-bits 4 --steps 1500 --lr 1e-3 --tag qat
uv run export.py --tag qat --bits 4 --scale tensor   # writes weights/model.bin
cd .. && pnpm test
node bench/accuracy.ts && node bench/speed.ts && node bench/size.ts
```

The corpus, dataset and training runs are ignored by git. The trained model is
in `weights/model.bin`.

## Repository

```
src/     tokenizer, features, weight loader, WebGPU and CPU runtimes
data/    corpus fetch, shiki labeling, dataset builder
train/   pytorch model, training, quantization, export
weights/ the trained model
bench/   accuracy, speed and size against shiki, prism and highlight.js
demo/    the demo and write-up
```

## License

MIT © Zidan Kazi. The repositories in the corpus and the highlighters it's
compared against keep their own licenses.
