/** Each maker's own color, so a model is recognized before its name is read. Keys are plain lowercase names. */
const COLORS: Record<string, string | [light: string, dark: string]> = {
  ai21labs: '#e0457b',
  alibaba: '#ff7018',
  allenai: '#ef4f97',
  alleninstituteforai: '#ef4f97',
  amazon: '#ff9f0a',
  anthropic: '#d47a5c',
  baidu: ['#2932e1', '#5a63f5'],
  bytedanceseed: '#3c8cff',
  cohere: ['#39594d', '#6f9f8c'],
  deepseek: ['#2b4bee', '#4d6bfe'],
  google: '#3aae58',
  ibm: ['#0f62fe', '#4589ff'],
  kimi: '#1480ff',
  lgairesearch: ['#a50034', '#e0356a'],
  meta: '#0a8dff',
  microsoft: '#00a0e8',
  minimax: '#f23d6e',
  mistral: '#fa3e0c',
  moonshotai: '#1480ff',
  nousresearch: ['#4b5563', '#9ca3af'],
  nvidia: '#76b900',
  openai: ['#262b29', '#d7dfdb'],
  perplexity: '#20808d',
  servicenow: '#4fbf40',
  stepfun: '#0b6cff',
  tencent: '#5cb8ff',
  thinkingmachines: ['#6b6f6d', '#a3aaa6'],
  upstage: '#835cff',
  xai: '#7b6fdd',
  xiaomi: '#ff6900',
  zai: '#2085ff',
}
const OTHER: [string, string] = ['#7d8c85', '#7d8c85']

export function makerColor(creator: string): { light: string; dark: string } {
  const found = COLORS[creator.toLowerCase().replace(/[^a-z0-9]/g, '')] ?? OTHER
  return typeof found === 'string' ? { light: found, dark: found } : { light: found[0], dark: found[1] }
}

/** Near-black or white, whichever reads better on the color. */
export function inkOn(hex: string): string {
  const [r, g, b] = [1, 3, 5].map((i) => {
    const c = parseInt(hex.slice(i, i + 2), 16) / 255
    return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4
  })
  const l = 0.2126 * r! + 0.7152 * g! + 0.0722 * b!
  return 1.05 / (l + 0.05) >= (l + 0.05) / 0.055 ? '#ffffff' : '#10201a'
}
