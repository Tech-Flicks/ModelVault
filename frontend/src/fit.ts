import type { ContextMemory, RankedModel, User, Variant } from './api'

export type Fit = 'gpu' | 'split' | 'none' | 'unknown'
const GB = 1e9

/** What is loaded next to a quant's weights, in bytes. */
export interface Extra {
  context: number
  projector: number
}

/** The memory a context of this many tokens takes. Without the model's shape this is a guess for a mid-sized model. */
export const contextMemory = (m: ContextMemory | null, tokens: number) =>
  m ? m.per_token * tokens + m.per_window_token * Math.min(tokens, m.window) + m.fixed : 100_000 * tokens

/** The weights, the context, and room to work in: 8% of the weights, and never less than half a GB. */
export function memoryNeeded(size: number, { context, projector }: Extra): number {
  const weights = size + projector
  return weights + Math.max(weights * 0.08, 0.5 * GB) + context
}

export function fit(size: number, extra: Extra, prefs: User['prefs']): Fit {
  const vram = (prefs.vram_gb ?? 0) * GB
  const ram = (prefs.ram_gb ?? 0) * GB
  if (!vram && !ram) return 'unknown'
  const need = memoryNeeded(size, extra)
  if (vram && need <= vram) return 'gpu'
  // Leave some system memory for everything else that is running.
  return need <= vram + ram * 0.8 ? 'split' : 'none'
}

export function fitLabel(f: Fit, prefs: User['prefs']): string {
  if (f === 'gpu') return 'Fits your GPU'
  if (f === 'split') return prefs.vram_gb ? 'GPU + RAM, slower' : 'Runs from RAM'
  return f === 'none' ? 'Too big' : ''
}

/** The best quality that runs well, or a sensible middle when we know nothing about the machine. */
export function recommend<V extends Pick<Variant, 'quant' | 'bits' | 'size' | 'complete'>>(variants: V[], extra: Extra, prefs: User['prefs']): V | undefined {
  const usable = variants.filter((v) => v.complete && (v.bits ?? 0) <= 8)
  const fits = (v: V) => fit(v.size, extra, prefs)
  const middle = ['Q4_K_M', 'UD-Q4_K_M', 'UD-Q4_K_XL', 'Q4_K_S', 'Q4_0']
    .map((q) => usable.find((v) => v.quant === q))
    .find(Boolean)
  if (!prefs.vram_gb && !prefs.ram_gb) return middle ?? usable[Math.floor(usable.length / 2)] ?? variants.find((v) => v.complete)
  const onGpu = usable.filter((v) => fits(v) === 'gpu').at(-1)
  if (onGpu) return onGpu
  // Sharing with system memory is slow, so go no bigger than a good 4-bit quant.
  if (middle && fits(middle) !== 'none') return middle
  return usable.filter((v) => fits(v) !== 'none').at(-1)
}

/**
 * The quant of a ranked model to run on this machine. Below 4 bits a model can fall far short of its
 * score, so on a ranking those do not count as fitting. Neither does a model that cannot read this many tokens.
 */
export function bestFit(m: RankedModel, tokens: number, prefs: User['prefs']): { quant: string; size: number; fit: Fit } | null {
  if (m.context_length && m.context_length < tokens) return null
  const extra = { context: contextMemory(m.memory, tokens), projector: m.projector }
  const good = m.quants.filter((q) => q.bits >= 4).map((q) => ({ ...q, complete: true }))
  const best = recommend(good, extra, prefs)
  return best ? { quant: best.quant, size: best.size, fit: fit(best.size, extra, prefs) } : null
}

export function quality(bits: number | null): string {
  if (!bits) return ''
  if (bits <= 2) return 'Smallest, clear quality loss'
  if (bits === 3) return 'Small, some quality loss'
  if (bits === 4) return 'Good balance'
  if (bits <= 6) return 'Close to the original'
  if (bits === 8) return 'Nearly identical'
  return 'Full precision'
}
