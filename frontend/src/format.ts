export function bytes(n: number): string {
  if (n >= 1e12) return `${(n / 1e12).toFixed(2)} TB`
  if (n >= 1e9) return `${(n / 1e9).toFixed(n >= 1e11 ? 0 : 1)} GB`
  if (n >= 1e6) return `${(n / 1e6).toFixed(0)} MB`
  return `${Math.max(0, n / 1e3).toFixed(0)} KB`
}

const compact = new Intl.NumberFormat('en', { notation: 'compact', maximumFractionDigits: 1 })
export const count = (n: number | null | undefined) => (n == null ? '–' : compact.format(n))

export function params(n: number | null | undefined): string | null {
  if (!n) return null
  if (n >= 1e12) return `${(n / 1e12).toFixed(1)}T`
  if (n >= 1e9) return `${n >= 1e10 ? Math.round(n / 1e9) : (n / 1e9).toFixed(1).replace('.0', '')}B`
  return `${Math.round(n / 1e6)}M`
}

export const context = (n: number | null | undefined) =>
  !n ? null : n >= 1048576 ? `${+(n / 1048576).toFixed(1)}M` : n >= 1024 ? `${Math.round(n / 1024)}K` : `${n}`

/** Index scores are shown the way Artificial Analysis shows them, as whole numbers. */
export const score = (n: number) => Math.round(n).toString()

const relative = new Intl.RelativeTimeFormat('en', { numeric: 'auto' })
/** Takes an ISO string or Unix seconds. */
export function ago(when: string | number): string {
  const s = (typeof when === 'number' ? when * 1000 : Date.parse(when)) / 1000 - Date.now() / 1000
  const a = Math.abs(s)
  if (a < 60) return 'just now'
  if (a < 3600) return relative.format(Math.round(s / 60), 'minute')
  if (a < 86400) return relative.format(Math.round(s / 3600), 'hour')
  if (a < 86400 * 30) return relative.format(Math.round(s / 86400), 'day')
  if (a < 86400 * 365) return relative.format(Math.round(s / 86400 / 30), 'month')
  return relative.format(Math.round(s / 86400 / 365), 'year')
}

/** "today at 11:00 PM", in the time zone of whoever is looking. Takes Unix seconds. */
export function clock(when: number): string {
  const d = new Date(when * 1000)
  const day = (n: number) => new Date(new Date().setDate(new Date().getDate() + n)).toDateString()
  const name =
    d.toDateString() === day(0) ? 'today'
    : d.toDateString() === day(1) ? 'tomorrow'
    : d.toLocaleDateString('en', { weekday: 'long', month: 'short', day: 'numeric' })
  return `${name} at ${d.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' })}`
}

export function duration(s: number): string {
  if (!isFinite(s)) return ''
  if (s < 60) return `${Math.ceil(s)}s`
  if (s < 3600) return `${Math.round(s / 60)} min`
  return `${Math.floor(s / 3600)} h ${Math.round((s % 3600) / 60)} min`
}

export const task = (t: string) => t.replaceAll('-', ' ').replace(/^./, (c) => c.toUpperCase())

/** What to show next to a model's name in the library. A folder inside a repository is labelled with its own name, which is the title already. */
export const chipLabel = (i: { format: string; label: string; name: string; quant: string | null }) =>
  i.format === 'folder' && i.label !== i.name ? i.label : i.quant

/** For use between double quotes in a command that people paste. File names come from strangers. */
export const quoted = (text: string) => `"${text.replace(/[$`"]/g, '\\$&')}"`
