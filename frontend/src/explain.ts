// Plain-English explanations of every brick, and of the shapes flowing between them.
// The goal is understanding: what a brick does, why you'd use it, and what to look for
// in the live preview of your own example.

import type { DatasetInfo } from './api'

export type Explainer = {
  what: string // what it does, mechanically, in plain words
  why: string // why a builder would use it
  look?: string // what to notice in the live preview
}

const ACTIVATION_WHY =
  'Without a bend like this between layers, any stack of Linear or Conv layers collapses into one big Linear layer and can only learn straight-line rules.'

const ATTENTION_LOOK =
  'The attention picture shows who looks at whom: each row is a position, each column is a position it can look at, brighter means more attention. With Causal on, the top-right half stays empty because no position may see the future. Before training, attention is spread evenly; training teaches it where to look.'

export const EXPLAIN: Record<string, Explainer> = {
  Input: {
    what: 'Where your data enters. Every example becomes numbers: an image becomes one number per pixel, a table row one number per column, text one id per character (or per word piece, for models downloaded from Hugging Face).',
    why: 'A model only ever sees numbers. Everything after this brick is math on these numbers.',
    look: 'This is the example the model is reading right now. Use the arrows on the example card to try others.',
  },
  Output: {
    what: "The model's answer. For classification it's one score per class, shown as probabilities. For a language model it's a guess for the next character (or word piece) at every position.",
    why: 'Training compares this answer with the right one, then nudges every weight in the model so the right answer becomes a little more likely. That is all "learning" is.',
    look: 'Before training the answer is a guess: every class gets roughly the same probability. After training, the right one should stand out.',
  },
  Linear: {
    what: 'Each output number is a weighted sum of all the input numbers, plus a bias. The weights are what the model learns.',
    why: 'The workhorse layer. Linear layers with an activation (like ReLU) between them can learn curved, complicated rules.',
    look: 'Each bar or cell is one output number: orange is positive, blue negative. With random weights they are a jumble; training makes them mean something.',
  },
  Embedding: {
    what: 'A lookup table. Each token id (a character, or a word piece) picks one row of numbers from the table, so it becomes a list of numbers the model can do math on.',
    why: 'An id like 17 means nothing by itself. During training, tokens that behave alike (like vowels, or like "cat" and "dog") end up with similar rows.',
    look: 'Each row of the picture is one token of your text. The same token always gets the same row of colors.',
  },
  Conv2d: {
    what: 'A small grid of weights, called a filter, slides over the image. At each spot it multiplies the patch underneath and adds it up. Each filter makes one new map.',
    why: 'The same filter is reused everywhere, so a pattern like an edge is found wherever it appears, with very few weights.',
    look: "Each small picture is one filter's map. Orange means the filter matched strongly there, blue the opposite. Random filters already blur, sharpen or outline the image; training turns them into stroke and edge detectors.",
  },
  Conv1d: {
    what: 'Like Conv 2D, but the filter slides along one direction: a short window moves along a signal or sequence.',
    why: 'Finds local patterns in time series, audio or other sequences.',
    look: 'Rows are filters, columns are positions along the sequence.',
  },
  ConvTranspose2d: {
    what: 'The opposite of pooling: each number is spread over a bigger area, so the maps grow (stride 2 doubles width and height).',
    why: 'Builds images back up, for example in autoencoders and image generators.',
    look: 'The maps come out bigger than they went in.',
  },
  MaxPool2d: {
    what: 'Splits each map into small windows and keeps only the biggest number in each window.',
    why: 'Shrinks the maps so later layers are faster and see a wider area at once. It also makes the model care less about exactly where a feature is.',
    look: 'Compare with the brick above: the same maps, smaller and a bit blockier.',
  },
  AvgPool2d: {
    what: 'Splits each map into small windows and keeps the average of each window.',
    why: 'Shrinks the maps like Max Pool, but smoother.',
    look: 'Compare with the brick above: the same maps, smaller and softer.',
  },
  GlobalAvgPool: {
    what: 'Averages each whole map down to a single number: how strongly did this filter fire anywhere in the image?',
    why: 'A compact way to go from image maps to a list of numbers a classifier can use, with no extra weights.',
    look: 'One number per map.',
  },
  ReLU: {
    what: 'Keeps positive numbers as they are and turns every negative number into zero.',
    why: ACTIVATION_WHY + ' ReLU is the simplest bend that works.',
    look: 'Compare with the brick above: all the blue is gone. Roughly half the numbers become exactly zero.',
  },
  ReLU6: {
    what: 'Like ReLU, negative numbers become zero, but it also stops at 6: nothing grows bigger than that.',
    why: ACTIVATION_WHY + ' MobileNet uses it because small, capped numbers can be stored cheaply on phones without losing much.',
    look: 'Like ReLU, the blue is gone. The brightest spots are cut off at 6.',
  },
  Formula: {
    what: 'Your own activation: the formula is applied to every number on its own. a and b, if you use them, are numbers the model learns while it trains.',
    why: ACTIVATION_WHY + ' Trying your own curve shows what makes a good one: it needs a bend, a slope that is not zero everywhere, and numbers that do not blow up.',
    look: "Its curve shows what it does to any number. The dots are this example's numbers going in, and each comes out at the height of the curve above it.",
  },
  GELU: {
    what: 'A smooth version of ReLU: large negative numbers become about zero, small ones are let through a little.',
    why: ACTIVATION_WHY + ' GELU is the usual choice in transformers like GPT.',
    look: 'Like ReLU, most of the blue fades away, but softly.',
  },
  SiLU: {
    what: 'A smooth version of ReLU (x times sigmoid of x): negatives are mostly squashed, positives kept.',
    why: ACTIVATION_WHY,
    look: 'Most of the blue fades away.',
  },
  Tanh: {
    what: 'Squashes every number into the range -1 to 1.',
    why: ACTIVATION_WHY + ' Tanh keeps values bounded, which is why recurrent layers use it inside.',
    look: 'Big values flatten out at the extremes.',
  },
  Sigmoid: {
    what: 'Squashes every number into the range 0 to 1.',
    why: 'Useful as a gate (how much to let through) or for yes/no answers. Not needed before the Output; training handles that.',
    look: 'Everything becomes positive.',
  },
  LeakyReLU: {
    what: 'Like ReLU, but negative numbers are multiplied by a small slope instead of becoming zero.',
    why: ACTIVATION_WHY + ' The small slope avoids units that get stuck at zero forever.',
    look: 'The blue turns very faint instead of disappearing.',
  },
  Softmax: {
    what: 'Turns a list of scores into probabilities between 0 and 1 that add up to 1.',
    why: 'Makes scores readable as probabilities. Not needed before the Output for classification: training applies it for you.',
    look: 'All values become positive and small, adding up to 1.',
  },
  BatchNorm: {
    what: 'Rescales each channel so its values average about 0 with a spread of about 1, using averages collected over many examples during training.',
    why: 'Keeps numbers in a healthy range from layer to layer, so deep networks train faster and more reliably.',
    look: 'Before training it has collected no averages yet, so it barely changes anything.',
  },
  LayerNorm: {
    what: 'Rescales the numbers at each position so they average 0 with a spread of 1.',
    why: 'Keeps values stable as they pass through many layers. Standard in transformers.',
    look: 'Rows become more even: no row is much brighter than the others.',
  },
  Dropout: {
    what: 'During training, randomly sets some of the numbers to zero at every step. When the model is used for real, it does nothing.',
    why: 'Forces the model not to rely on any single number, which makes it less likely to memorize the training data (overfitting).',
    look: 'This preview shows the model making a prediction, so what comes out is identical to what went in.',
  },
  Flatten: {
    what: 'Lays all the numbers out in one long row. Nothing is computed; it only rearranges.',
    why: 'Linear layers need a flat list of numbers, so Flatten sits between image layers and Linear layers.',
    look: 'The same numbers as the maps above, now as one long strip.',
  },
  Reshape: {
    what: 'Arranges the same numbers into a different shape. Nothing is computed.',
    why: 'Lets you read data a different way, for example treating each row of an image as one step of a sequence.',
    look: 'The same values in a new arrangement.',
  },
  Add: {
    what: 'Adds its inputs together, number by number.',
    why: "Used for skip (residual) connections: a block only has to learn a correction to its input instead of starting from scratch. That's what makes very deep networks trainable.",
    look: 'The result mixes the patterns of both inputs.',
  },
  Multiply: {
    what: 'Multiplies its inputs together, number by number.',
    why: 'Used for gating: one input decides how much of the other gets through.',
  },
  Concat: {
    what: 'Puts its inputs side by side into one bigger set of numbers.',
    why: 'Combines what different branches of the model found.',
  },
  LSTM: {
    what: 'Reads the sequence one step at a time and keeps a memory (a list of numbers) that it updates at every step. Gates decide what to keep and what to forget.',
    why: 'Good for sequences where order matters and important context can be far back.',
    look: 'With output "last", you see the memory after reading the whole sequence.',
  },
  GRU: {
    what: 'Like LSTM, it reads one step at a time and updates a memory, but with a simpler set of gates.',
    why: 'Often as good as LSTM, with fewer weights.',
    look: 'With output "last", you see the memory after reading the whole sequence.',
  },
  SelfAttention: {
    what: 'Every position looks at the other positions and takes a weighted mix of them. The weights, called attention, say how much each position looks at each other one.',
    why: 'Lets the model connect related parts of a sequence no matter how far apart they are. This is the core idea behind transformers and GPT.',
    look: ATTENTION_LOOK,
  },
  TransformerBlock: {
    what: 'Self-attention (positions share information with each other), then a small two-layer network applied to each position separately. Skip connections and Layer Norm wrap both parts.',
    why: 'The building block of GPT and most modern AI models. More blocks make a smarter but slower model.',
    look: ATTENTION_LOOK,
  },
  PositionalEmbedding: {
    what: 'Adds a learned list of numbers for each position, so position 1 looks different from position 2.',
    why: 'Attention on its own ignores order: "dog bites man" and "man bites dog" would look the same. This tells the model where everything sits.',
    look: 'Before training the position numbers are tiny, so the output looks almost the same as the input.',
  },
  SequencePool: {
    what: 'Averages (or takes the maximum of) all the positions, giving one list of numbers for the whole sequence. Or keeps only the first position.',
    why: 'Turns a sequence into one summary that a classifier can use. Models with a class token (BERT, ViT) keep the first position, where attention has gathered the meaning of the whole input.',
    look: 'The whole sequence above, summed up as one list.',
  },
  ToSequence: {
    what: 'Turns maps into a sequence: every spot of the picture becomes one position, carrying one number from each map.',
    why: 'This is how a vision transformer reads a photo: a filter cuts it into small squares, and each square becomes one "word" that attention can compare with all the others.',
    look: 'Each row is one square of the photo, read left to right and top to bottom.',
  },
  ClassToken: {
    what: 'Puts one extra learned position in front of the sequence. It starts the same for every input.',
    why: 'It belongs to no part of the input, so attention can use it to gather what the whole input means. The answer is read from it at the end.',
    look: 'The first row is the class token; the rest are the positions that came in.',
  },
}

// ---------------------------------------------------------------- shapes in plain words
const n = (v: number) => v.toLocaleString()
const total = (s: number[]) => s.reduce((a, b) => a * b, 1)

type Ctx = { info: DatasetInfo | null; brick?: string }

/** "[32, 28, 28]" -> "32 maps of 28×28" */
export function plainShape(shape: number[] | null | undefined, { info, brick }: Ctx): string {
  if (!shape) return '—'
  const text = info?.kind === 'text' || info?.kind === 'sentences'
  const unit = info?.tokenizer ? 'word pieces' : 'characters'
  if (brick === 'Input') {
    if (shape.length === 3 && (shape[0] === 1 || shape[0] === 3))
      return shape[0] === 1
        ? `a grayscale image of ${shape[1]}×${shape[2]} pixels`
        : `a color image of ${shape[1]}×${shape[2]} pixels (red, green and blue for each)`
    if (shape.length === 1 && text) return `${n(shape[0])} ${unit}, each as an id number`
    if (shape.length === 1 && info?.kind === 'tabular') return `a table row as ${n(shape[0])} numbers`
    if (shape.length === 1 && shape[0] === 2) return 'a point: 2 numbers (x and y)'
  }
  if (brick === 'Output' && info) {
    if (info.task === 'classification' && shape.length === 1) return `${n(shape[0])} scores, one per class`
    if (info.task === 'next_token' && shape.length === 2)
      return `${n(shape[1])} scores at each of the ${n(shape[0])} positions, one per possible next ${info.tokenizer ? 'word piece' : 'character'}`
    if (info.task === 'regression' && total(shape) === 1) return 'one number'
  }
  if (shape.length === 3) {
    const maps = shape[0] === 1 ? '1 map' : `${n(shape[0])} maps`
    return `${maps} of ${shape[1]}×${shape[2]} (${n(total(shape))} numbers)`
  }
  if (shape.length === 2) {
    if (shape[1] === 1) return `a sequence of ${n(shape[0])} numbers`
    const where = text && shape[0] === info?.context ? unit : 'positions'
    return `${n(shape[0])} ${where}, ${n(shape[1])} numbers each (${n(total(shape))} in total)`
  }
  if (shape.length === 1) return shape[0] === 1 ? 'one number' : `a list of ${n(shape[0])} numbers`
  return `${n(total(shape))} numbers`
}

const hw = (s: number[]) => `${s[s.length - 2]}×${s[s.length - 1]}`

/** One sentence on what this brick does to *your* model's data, from the live shapes. */
export function plainChange(
  brick: string,
  p: Record<string, unknown>,
  ins: (number[] | null | undefined)[],
  out: number[] | null | undefined,
  info: DatasetInfo | null,
): string | null {
  const i = ins[0]
  if (!out || (brick !== 'Input' && !i)) return null
  const sameSize = i && out && i.length === out.length && hw(i) === hw(out)
  switch (brick) {
    case 'Linear': {
      const fin = i![i!.length - 1]
      const each =
        i!.length === 2 ? ` This happens separately at each of the ${n(i![0])} positions, with the same weights.` : ''
      return `Each of the ${n(Number(p.out_features))} outputs is a weighted sum of all ${n(fin)} inputs: ${n(fin * Number(p.out_features))} weights${p.bias ? ` plus ${n(Number(p.out_features))} biases` : ''}.${each}`
    }
    case 'Conv2d': {
      const size = sameSize ? `They keep the ${hw(out)} size.` : `The size goes from ${hw(i!)} to ${hw(out)}.`
      const g = Number(p.groups ?? 1)
      if (g > 1 && g === i![0])
        return `${n(Number(p.out_channels))} filters of ${p.kernel_size}×${p.kernel_size}, each looking at only its own map (a depthwise conv): far fewer weights than mixing all ${n(i![0])} maps. ${size}`
      if (g > 1)
        return `${n(Number(p.out_channels))} filters of ${p.kernel_size}×${p.kernel_size} in ${g} groups; each group only looks at its own ${n(i![0] / g)} of the ${n(i![0])} maps. ${size}`
      return `${n(Number(p.out_channels))} filters, each looking at ${p.kernel_size}×${p.kernel_size} patches across all ${n(i![0])} input map${i![0] === 1 ? '' : 's'}, make ${n(out[0])} new maps. ${size}`
    }
    case 'Conv1d':
      return `${n(Number(p.out_channels))} filters slide a window of ${p.kernel_size} along the sequence of ${n(i![1])} steps.`
    case 'ConvTranspose2d':
      return `Grows the maps from ${hw(i!)} to ${hw(out)}, making ${n(out[0])} new maps.`
    case 'MaxPool2d':
    case 'AvgPool2d': {
      const k = Number(p.kernel_size)
      return `Keeps the ${brick === 'MaxPool2d' ? 'biggest number' : 'average'} of each ${k}×${k} window: each of the ${n(out[0])} maps shrinks from ${hw(i!)} to ${hw(out)}.`
    }
    case 'GlobalAvgPool':
      return `Each of the ${n(i![0])} maps of ${hw(i!)} becomes one number: its average.`
    case 'Flatten':
      return `Lays the ${plainShape(i, { info })} out as one row of ${n(total(out))} numbers.`
    case 'Reshape':
      return `Rearranges the same ${n(total(out))} numbers from [${i!.join(', ')}] into [${out.join(', ')}].`
    case 'ReLU':
    case 'ReLU6':
    case 'GELU':
    case 'SiLU':
    case 'Tanh':
    case 'Sigmoid':
    case 'LeakyReLU':
    case 'Formula':
      return `Works on each of the ${n(total(out))} numbers on its own, so the shape doesn't change.`
    case 'ToSequence':
      return `Each of the ${n(i![1] * i![2])} spots of the ${hw(i!)} maps becomes one position, with its ${n(i![0])} numbers.`
    case 'ClassToken':
      return `Puts one learned position in front: ${n(i![0])} positions become ${n(out[0])}.`
    case 'Softmax':
      return `Turns each group of ${n(out[out.length - 1])} scores into probabilities that add up to 1.`
    case 'Dropout':
      return `In training, about ${Math.round(Number(p.p) * 100)}% of the ${n(total(out))} numbers are zeroed at random each step. Here (predicting) nothing changes.`
    case 'BatchNorm':
      return `Rescales each of the ${n(i![0])} channels on its own.`
    case 'LayerNorm':
      return i!.length === 2
        ? `Rescales the ${n(i![1])} numbers at each of the ${n(i![0])} positions.`
        : `Rescales the ${n(total(i!))} numbers together.`
    case 'Embedding':
      return `Looks up a row of ${n(Number(p.embedding_dim))} numbers for each of the ${n(i![0])} ${info?.tokenizer ? 'word pieces' : 'characters'}, from a table with ${n(Number(p.num_embeddings))} rows (one per possible ${info?.tokenizer ? 'word piece' : 'character'}).`
    case 'PositionalEmbedding':
      return `Adds a different learned list of ${n(i![1])} numbers to each of the ${n(i![0])} positions.`
    case 'SelfAttention':
    case 'TransformerBlock': {
      const heads = Number(brick === 'SelfAttention' ? p.num_heads : p.nhead)
      const who = p.causal ? 'only the positions before it (and itself)' : 'every position'
      const ff = brick === 'TransformerBlock' ? ` Then a small network (${n(Number(p.dim_feedforward))} wide) processes each position.` : ''
      return `Each of the ${n(i![0])} positions looks at ${who} through ${heads} attention head${heads === 1 ? '' : 's'}, and mixes in what it finds.${ff} The shape stays the same.`
    }
    case 'SequencePool':
      if (p.mode === 'first') return `Keeps only the first of the ${n(i![0])} positions: one list of ${n(out[0])} numbers.`
      return `${p.mode === 'max' ? 'Takes the maximum' : 'Averages'} over all ${n(i![0])} positions: one list of ${n(out[0])} numbers.`
    case 'LSTM':
    case 'GRU':
      return `Reads ${n(i![0])} steps one by one, keeping a memory of ${n(Number(p.hidden_size))} numbers. ${p.output === 'last' ? 'Outputs the memory after the last step.' : 'Outputs the memory after every step.'}`
    case 'Add':
      return `Adds ${ins.length} inputs of the same shape, number by number.`
    case 'Multiply':
      return `Multiplies ${ins.length} inputs of the same shape, number by number.`
    case 'Concat':
      return `Joins ${ins.length} inputs into ${plainShape(out, { info })}.`
    case 'Input':
      return info ? `One example from ${info.name}: ${plainShape(out, { info, brick: 'Input' })}.` : null
    case 'Output':
      if (!info) return null
      if (info.task === 'classification')
        return `${n(out[0])} scores, turned into a probability for each class: ${(info.class_names ?? []).slice(0, 4).join(', ')}${(info.class_names?.length ?? 0) > 4 ? '…' : ''}`
      if (info.task === 'next_token')
        return `At every position, a probability for each ${info.tokenizer ? 'word piece' : 'character'} that could come next.`
      return 'The predicted value.'
    default:
      return null
  }
}

/** 2-D data: what to notice in a brick's pictures of the whole plane.
 * `place`: is this the first brick after the Input, the last one before the Output, or in between? */
export function planeHint(brick: string, learned: boolean, place: 'first' | 'middle' | 'last'): string | null {
  const after = learned ? '' : ' Press ▶ Learn and watch them move.'
  switch (brick) {
    case 'Linear':
      if (place === 'first')
        return `Each unit is one straight line across the plane: orange on one side, blue on the other, stronger the further you go. On its own, a Linear brick can only draw straight lines.${after}`
      if (place === 'last')
        return `One square per answer. At every spot, the answer whose square is most orange wins, and that is exactly the guess map on the Output brick.${after}`
      return `Each unit adds up all the folds from the brick before it, each with its own weight. Adding folds together is how straight lines turn into corners, curves and rings.${after}`
    case 'ReLU':
    case 'ReLU6':
    case 'LeakyReLU':
      return 'The blue side of each line is flattened to zero, so a line becomes a fold: flat on one side, rising on the other. Folds are what let the next bricks draw corners and curves. A unit that is dark everywhere is "dead".'
    case 'GELU':
    case 'SiLU':
      return 'Like ReLU, the negative side is pushed toward zero, but with a smooth bend instead of a sharp fold.'
    case 'Tanh':
    case 'Sigmoid':
      return 'Each line becomes a soft step: the color saturates far from the line and changes quickly near it.'
    case 'Dropout':
      return "While training, random units are switched off so the model can't lean on any single one. When looking (as here) it changes nothing."
    case 'BatchNorm1d':
    case 'LayerNorm':
      return 'Re-centers and rescales each unit so its values stay in a comfortable range. The shapes stay the same.'
    default:
      return null
  }
}

// ---------------------------------------------------------------- the way back (one learning step, slowly)
/** How much blame reached a brick, in words, compared with the brick that got the most. */
export function blameWord(b: number, max: number): string {
  const r = max > 0 ? b / max : 0
  return r >= 0.5 ? 'strong' : r >= 0.1 ? 'some' : r >= 0.01 ? 'weak' : 'almost none'
}

/** What a brick does with the push on the way back, in plain words. */
export function wayBack(brick: string, p: Record<string, unknown>, e: { off?: number; weights?: { rows?: number } } | undefined, info: DatasetInfo | null): string {
  const off = e?.off !== undefined ? Math.round(e.off * 100) : null
  switch (brick) {
    case 'Linear':
      return 'The push travels back through its weights: each number that came in learns how it should have been different, more for the ones wired strongly to the outputs that were pushed. Its own weights learn how to change too (see the nudge).'
    case 'Conv2d':
    case 'Conv1d':
    case 'ConvTranspose2d':
      return "The push travels back through its filters to every spot of every map that came in: a spot is blamed where it matched a filter whose output was pushed. The filters themselves learn how to change too."
    case 'ReLU':
    case 'ReLU6':
      return `It only passes the push back where its numbers were above zero on the way forward${off !== null ? `: here ${off}% were zero, so they pass nothing back` : ''}. Whatever made those numbers learns nothing from this example.`
    case 'LeakyReLU':
      return 'It passes the push back where its numbers were above zero, and a small part of it where they were below.'
    case 'GELU':
    case 'SiLU':
      return 'It passes the push back, scaled by how steep its curve was at each number: almost nothing where the number was very negative.'
    case 'Tanh':
    case 'Sigmoid':
      return 'It passes the push back, scaled by how steep its curve was at each number. Where the curve is flat (numbers far from zero) almost nothing gets through: in deep stacks this is how the blame fades away.'
    case 'Formula':
      return 'It passes the push back multiplied by the slope of your curve at each number (the lower line in its curve): where the curve is flat almost nothing gets through, where it is steep the push grows. If it uses a or b, they learn how to change too.'
    case 'Softmax':
      return 'It passes the push back so that the scores move together: raising one probability means lowering the others.'
    case 'MaxPool2d':
      return 'Only the biggest number of each window counted on the way forward, so only it gets the push. The others get no blame.'
    case 'AvgPool2d':
      return 'Each window was an average, so the push is shared equally by every number in the window.'
    case 'GlobalAvgPool':
      return "Each map was averaged into one number, so that number's push is spread evenly over the whole map."
    case 'BatchNorm':
    case 'LayerNorm':
      return 'It passes the push back, rescaled the same way it rescaled the numbers. Its own scale and shift learn how to change too.'
    case 'Dropout':
      return 'Dropout is off while looking at one example, so it passes the push back unchanged.'
    case 'Flatten':
    case 'Reshape':
    case 'ToSequence':
      return 'It only rearranged the numbers, so the push goes back rearranged the other way: every number gets its own push.'
    case 'Add':
      return 'Add hands the same push to each of its inputs. That is why a skip connection works as a shortcut: the blame reaches earlier bricks without fading.'
    case 'Multiply':
      return 'Each input gets the push times the other inputs: where the other was big, the blame is big.'
    case 'Concat':
      return 'The push is split back into the parts that were joined, each going to the brick it came from.'
    case 'SelfAttention':
    case 'TransformerBlock':
      return 'The push goes back through attention to every position this one looked at, more to the ones it looked at most, and into all of its weights.'
    case 'Embedding':
      return `The push reaches the token table. Only the rows of tokens that are in this example change${e?.weights?.rows ? ` (${e.weights.rows} rows)` : ''}: a token the model never sees here learns nothing.`
    case 'PositionalEmbedding':
      return 'It passes the push back unchanged, and the numbers it added for each position learn how to change.'
    case 'ClassToken':
      return 'The class token learns how it should start, and the rest of the push goes back to the positions behind it.'
    case 'SequencePool':
      return p.mode === 'first'
        ? 'Only the first position was kept, so only it gets the push.'
        : p.mode === 'max'
          ? 'Only the biggest number at each feature counted, so only it gets the push.'
          : 'It averaged the positions, so the push is shared equally by all of them.'
    case 'LSTM':
    case 'GRU':
      return 'The push travels back through the steps it read, from the last to the first, fading the further back it goes.'
    case 'Input':
      return info?.kind === 'image'
        ? "The push reaches the pixels: orange where a brighter pixel would have helped the right answer, blue where a darker one would have. The data can't change, but this is what Why this guess? is built on."
        : "The push reaches the input itself: which way each number would have to move to help the right answer. The data can't change, but this is what Why this guess? is built on."
    default:
      return 'It passes the push back to the brick before it.'
  }
}
