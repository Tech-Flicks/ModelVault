export type Theme = 'system' | 'light' | 'dark'
const dark = matchMedia('(prefers-color-scheme: dark)')

export const savedTheme = () => (localStorage.getItem('theme') as Theme | null) ?? 'system'

export function applyTheme(theme: Theme = savedTheme()) {
  localStorage.setItem('theme', theme)
  document.documentElement.dataset.theme = theme === 'system' ? (dark.matches ? 'dark' : 'light') : theme
}
dark.addEventListener('change', () => applyTheme())
