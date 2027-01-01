import { useMutation } from '@tanstack/react-query'
import { api, type AuthState, queryClient, useUser } from './api'
import { context } from './format'
import { useToast } from './ui'

export const DEFAULT_CONTEXT = 8192
const STOPS = Array.from({ length: 9 }, (_, i) => 4096 * 2 ** i)

/** The lengths to choose from, up to the most a model can read. */
export const contextStops = (max?: number | null) => (max ? [...STOPS.filter((s) => s < max), max] : STOPS)

/** The longest choice that is not above what this person wants. */
export const nearestStop = (stops: number[], wanted: number) => stops.findLast((s) => s <= wanted) ?? stops[0]

/** How many tokens this person wants to use. Shared by every page, shown at once, and saved with their account. */
export function useContextLength() {
  const toast = useToast()
  const save = useMutation({
    scope: { id: 'context' },
    mutationFn: (n: number) => api('/auth/context', 'PUT', { context: n }),
    onError: (e) => {
      toast(`Your context length was not saved. ${e.message}`, true)
      queryClient.invalidateQueries({ queryKey: ['auth'] })
    },
  })
  const change = (n: number) => {
    queryClient.cancelQueries({ queryKey: ['auth'] })
    queryClient.setQueryData<AuthState>(['auth'], (old) =>
      old?.user ? { ...old, user: { ...old.user, prefs: { ...old.user.prefs, context: n } } } : old,
    )
    save.mutate(n)
  }
  return [useUser().prefs.context ?? DEFAULT_CONTEXT, change] as const
}

export function ContextSlider({ value, stops, onChange }: { value: number; stops: number[]; onChange: (n: number) => void }) {
  return (
    <div>
      <input
        type="range"
        aria-label="Context length"
        aria-valuetext={`${context(value)} tokens`}
        min={0}
        max={stops.length - 1}
        value={stops.indexOf(value)}
        disabled={stops.length < 2}
        onChange={(e) => onChange(stops[+e.target.value])}
        className="accent-accent block w-full cursor-pointer"
      />
      <div className="text-muted mt-1 flex justify-between text-xs tabular-nums" aria-hidden>
        {stops.map((s) => (
          <span key={s} className={s === value ? 'text-ink w-4 text-center font-semibold' : 'w-4 text-center'}>
            <span className="-mx-4">{context(s)}</span>
          </span>
        ))}
      </div>
    </div>
  )
}
