import { useMutation } from '@tanstack/react-query'
import { ArrowDownToLine, ChartColumn, Search, SlidersHorizontal, Table2 } from 'lucide-react'
import { type CSSProperties, type ReactNode, useMemo, useRef, useState } from 'react'
import { Link, useSearchParams } from 'react-router'
import { api, type AuthState, type Chart, queryClient, type RankedModel, useLeaderboard, useUser } from '../api'
import { contextStops, nearestStop, useContextLength } from '../context'
import { bestFit, fitLabel } from '../fit'
import { ago, bytes, context, score } from '../format'
import { inkOn, makerColor } from '../makers'
import { Button, cx, Dialog, Empty, Logo, PageTitle, Problem, ScoreCredit, Spinner, useToast } from '../ui'

const TOP = 30
const DEFAULT: Chart = { base: 'top', fits: 'any', added: [], removed: [] }
const BASES = [
  ['top', `Top ${TOP}`],
  ['open', `Top ${TOP} to download`],
  ['none', 'None'],
] as const

const fullName = (m: RankedModel) => (m.setting ? `${m.name} (${m.setting})` : m.name)

/** Which models this person's machine runs, and with which quant. Null until they enter its memory. */
type Fits = Map<string, NonNullable<ReturnType<typeof bestFit>>> | null

const modelLink = (m: RankedModel, fits: Fits) => {
  const best = fits?.get(m.id)
  return `/m/${m.repo}${best ? `?quant=${encodeURIComponent(best.quant)}` : ''}`
}

function baseIds(base: Chart['base'], models: RankedModel[]): Set<string> {
  const from = base === 'top' ? models : base === 'open' ? models.filter((m) => m.repo) : []
  return new Set(from.slice(0, TOP).map((m) => m.id))
}

function shownIds(chart: Chart, models: RankedModel[]): Set<string> {
  const ids = baseIds(chart.base, models)
  chart.removed.forEach((id) => ids.delete(id))
  chart.added.forEach((id) => ids.add(id))
  return ids
}

/** Only the difference from the starting point is kept, so new top models still show up by themselves. */
function withModels(chart: Chart, models: RankedModel[], ids: string[], show: boolean): Chart {
  const base = baseIds(chart.base, models)
  const added = new Set(chart.added)
  const removed = new Set(chart.removed)
  for (const id of ids) {
    added.delete(id)
    removed.delete(id)
    if (show && !base.has(id)) added.add(id)
    if (!show && base.has(id)) removed.add(id)
  }
  return { ...chart, added: [...added], removed: [...removed] }
}

/** The saved chart. Changes show at once and are saved one after another, so the last one wins. */
function useChart() {
  const toast = useToast()
  const chart = useUser().prefs.chart ?? DEFAULT
  const save = useMutation({
    scope: { id: 'chart' },
    mutationFn: (next: Chart) => api('/auth/chart', 'PUT', next),
    onError: (e) => {
      toast(`Your chart was not saved. ${e.message}`, true)
      queryClient.invalidateQueries({ queryKey: ['auth'] })
    },
  })
  const change = (next: Chart) => {
    queryClient.cancelQueries({ queryKey: ['auth'] })
    queryClient.setQueryData<AuthState>(['auth'], (old) =>
      old?.user ? { ...old, user: { ...old.user, prefs: { ...old.user.prefs, chart: next } } } : old,
    )
    save.mutate(next)
  }
  return { chart, change }
}

export function Leaderboard() {
  const { data, error, refetch } = useLeaderboard()
  const user = useUser()
  const { chart, change } = useChart()
  const [url, setUrl] = useSearchParams()
  const [picking, setPicking] = useState(false)
  const table = url.get('view') === 'table'
  const { prefs } = user
  const [wantedContext, setContext] = useContextLength()
  const tokens = nearestStop(contextStops(), wantedContext)
  const models = data?.models ?? []
  const fits = useMemo<Fits>(() => {
    if (!prefs.vram_gb && !prefs.ram_gb) return null
    return new Map(
      models.flatMap((m) => {
        const best = bestFit(m, tokens, prefs)
        return best && best.fit !== 'none' ? [[m.id, best] as const] : []
      }),
    )
  }, [models, tokens, prefs.vram_gb, prefs.ram_gb])
  // A saved limit is ignored while the memory it needs is not known.
  const limit = !fits ? 'any' : chart.fits === 'gpu' && !prefs.vram_gb ? 'memory' : (chart.fits ?? 'any')
  // Everything below works on the models that pass the limit, so the top 30 becomes the top 30 that fit.
  const pool = useMemo(
    () => (limit === 'any' ? models : models.filter((m) => (limit === 'gpu' ? fits!.get(m.id)?.fit === 'gpu' : fits!.has(m.id)))),
    [models, fits, limit],
  )
  const ids = useMemo(() => shownIds(chart, pool), [chart, pool])
  const shown = pool.filter((m) => ids.has(m.id))

  if (!data) return error ? <Problem error={error} retry={refetch} /> : <Spinner />
  if (!data.enabled) {
    return (
      <>
        <PageTitle title="Leaderboard" />
        <Empty title="The leaderboard needs a free key">
          The scores come from <ScoreCredit />.{' '}
          {user.role === 'admin' ? (
            <>Save a key under <Link to="/settings" className="text-accent underline">Settings</Link> to see the ranking.</>
          ) : (
            'Ask an admin to save a key in Settings.'
          )}
        </Empty>
      </>
    )
  }
  if (!models.length) {
    return (
      <>
        <PageTitle title="Leaderboard" />
        {data.error ? <Problem error={data.error} retry={refetch} /> : <Spinner label="Getting the scores" />}
      </>
    )
  }

  return (
    <>
      <PageTitle title="Leaderboard">
        <Button icon={<SlidersHorizontal size={16} />} onClick={() => setPicking(true)}>
          {shown.length} of {pool.length} models
        </Button>
        {fits && (
          <select
            aria-label="Context length"
            title="How many tokens you want the model to read at once. Longer contexts need more memory."
            value={tokens}
            onChange={(e) => setContext(+e.target.value)}
            className="bg-surface border-line h-9 rounded-md border px-2.5 text-sm font-medium"
          >
            {contextStops().map((s) => <option key={s} value={s}>{context(s)} context</option>)}
          </select>
        )}
        {fits ? (
          <select
            aria-label="Hardware"
            value={limit}
            onChange={(e) => change({ ...chart, fits: e.target.value as Chart['fits'] })}
            className={cx('bg-surface h-9 rounded-md border px-2.5 text-sm font-medium', limit === 'any' ? 'border-line' : 'border-accent text-accent')}
          >
            <option value="any">Any hardware</option>
            {!!prefs.vram_gb && <option value="gpu">Fits my {prefs.vram_gb} GB GPU</option>}
            {!!prefs.ram_gb && <option value="memory">{prefs.vram_gb ? 'Fits my GPU and RAM, slower' : `Runs from my ${prefs.ram_gb} GB RAM`}</option>}
          </select>
        ) : (
          <Link to="/settings" className="text-accent text-sm font-medium underline">Add your GPU to see what fits</Link>
        )}
        <div className="border-line bg-surface flex rounded-md border p-0.5" role="group" aria-label="View">
          {([['', 'Chart', ChartColumn], ['table', 'Table', Table2]] as const).map(([view, label, Icon]) => (
            <button
              key={label}
              type="button"
              aria-label={label}
              title={label}
              aria-pressed={table === !!view}
              onClick={() => setUrl(view ? { view } : {}, { replace: true })}
              className={cx('flex h-8 w-9 items-center justify-center rounded', table === !!view ? 'bg-sunken text-ink' : 'text-muted hover:text-ink')}
            >
              <Icon size={16} />
            </button>
          ))}
        </div>
      </PageTitle>

      <section className="panel @container p-4 sm:p-6" aria-labelledby="chart-title">
        <h2 id="chart-title" className="text-lg font-semibold tracking-tight">Intelligence Index{data.version && ` v${data.version}`}</h2>
        <p className="text-muted mt-1 text-sm">
          By <ScoreCredit />, updated {ago(data.updated_at!)}. Each model at its best tested setting.
        </p>
        <p className="mt-3 flex items-center gap-2 text-sm">
          <ArrowDownToLine size={15} className="text-accent" /> You can download this model. Select it to open it.
        </p>
        {data.unchecked > 0 && (
          <p className="text-muted mt-1 text-sm" role="status">
            {data.checking
              ? `Looking for downloads on Hugging Face, ${data.unchecked} models to go.`
              : `Hugging Face could not be asked about ${data.unchecked} models. ModelVault tries again within 10 minutes of a visit.`}
          </p>
        )}
        {limit !== 'any' && (
          <p className="text-muted mt-1 text-sm">
            Only models that fit with a quant of 4 bits or more. <Link to="/settings" className="text-accent underline">Change your hardware</Link>
          </p>
        )}
        {data.error && <p className="text-warn mt-1 text-sm">These scores may be old, because the last update failed. {data.error}</p>}

        {!shown.length ? (
          <div className="mt-6">
            <Empty title={pool.length ? 'No models on the chart' : data.checking ? 'No fitting models found yet' : 'No ranked models fit'}>
              {!pool.length && (data.checking ? 'ModelVault is still looking them up. ' : 'Try a different hardware setting. ')}
              {pool.length > 0 && <Button className="mt-3" onClick={() => setPicking(true)}>Choose models</Button>}
            </Empty>
          </div>
        ) : table ? (
          <Table models={shown} fits={fits} />
        ) : (
          <>
            <Columns models={shown} fits={fits} />
            <Rows models={shown} fits={fits} />
          </>
        )}
      </section>
      <p className="text-muted mt-4 text-xs">
        Scores are for the original model. Smaller quants can perform worse. Downloads open the most downloaded GGUF version.
      </p>
      {picking && <Picker models={pool} limited={limit !== 'any'} chart={chart} shown={ids} change={change} onClose={() => setPicking(false)} />}
    </>
  )
}

// The chart ---------------------------------------------------------------------------------------

const PLOT = 300 // px
const LABELS = 138

const barColors = (m: RankedModel) => {
  const { light, dark } = makerColor(m.creator)
  return { '--bar': light, '--bar-dark': dark, '--on-bar': inkOn(light), '--on-bar-dark': inkOn(dark) } as CSSProperties
}
const BAR = 'bg-(--bar) text-(--on-bar) dark:bg-(--bar-dark) dark:text-(--on-bar-dark)'

/** A link when the model can be downloaded. Otherwise it can still be focused, to read its details. */
function Mark({ model: m, fits, children, ...rest }: { model: RankedModel; fits: Fits; children: ReactNode; className: string; style?: CSSProperties }) {
  const label = `Number ${m.rank}, ${fullName(m)} by ${m.creator}, score ${score(m.score)}`
  return m.repo ? (
    <Link to={modelLink(m, fits)} aria-label={`${label}. Open ${m.repo}`} {...rest}>{children}</Link>
  ) : (
    <div role="img" tabIndex={0} aria-label={label} {...rest}>{children}</div>
  )
}

function Columns({ models, fits }: { models: RankedModel[]; fits: Fits }) {
  const frame = useRef<HTMLDivElement>(null)
  const [tip, setTip] = useState<{ model: RankedModel; x: number; y: number } | null>(null)
  const step = Math.max(...models.map((m) => m.score)) > 50 ? 20 : 10
  const top = Math.max(step, ...models.map((m) => m.score)) * 1.08 // leaves room for the highest number
  const ticks = Array.from({ length: Math.floor(top / step) + 1 }, (_, i) => i * step)
  const height = (value: number) => (Math.max(0, value) / top) * PLOT

  const point = (model: RankedModel, column: HTMLElement) => {
    const box = frame.current!.getBoundingClientRect()
    const at = column.getBoundingClientRect()
    const half = 128
    const x = Math.min(Math.max(at.left + at.width / 2 - box.left, half), box.width - half)
    setTip({ model, x, y: PLOT - height(model.score) - 26 })
  }

  return (
    <div ref={frame} className="relative mt-8 hidden @3xl:block" onPointerLeave={() => setTip(null)}>
      <div className="overflow-x-auto overflow-y-hidden" onScroll={() => setTip(null)}>
        <div className="relative pr-1 pl-16" style={{ minWidth: 68 + models.length * 31 }}>
          <div aria-hidden className="absolute inset-x-0 top-0" style={{ height: PLOT }}>
            {ticks.map((t) => (
              <div key={t} className="absolute inset-x-0 flex items-center" style={{ bottom: height(t), transform: 'translateY(50%)' }}>
                <span className="text-muted w-6 text-right text-xs tabular-nums">{t}</span>
                <span className="bg-line ml-3 h-px grow" />
              </div>
            ))}
          </div>
          <ol className="relative flex">
            {models.map((m) => (
              <li
                key={m.id}
                className="min-w-0 flex-1"
                onPointerEnter={(e) => point(m, e.currentTarget)}
                onFocus={(e) => point(m, e.currentTarget)}
                onBlur={() => setTip(null)}
              >
                <Mark model={m} fits={fits} className="group block rounded-md" style={barColors(m)}>
                  <div className="flex flex-col items-center justify-end" style={{ height: PLOT }}>
                    <span className="mb-1 text-sm font-semibold">{score(m.score)}</span>
                    <div
                      className={cx(BAR, 'flex w-[74%] max-w-14 items-end justify-center rounded-t transition-[filter] group-hover:brightness-110')}
                      style={{ height: height(m.score) }}
                    >
                      {m.repo && height(m.score) >= 28 && <ArrowDownToLine size={14} className="mb-2" />}
                    </div>
                  </div>
                  <div className="mt-2.5 flex justify-center"><Logo org={m.logo_org} size={22} /></div>
                  <div className="relative" style={{ height: LABELS }}>
                    <span
                      className={cx(
                        'absolute top-2 right-1/2 line-clamp-2 w-38 origin-top-right -rotate-55 text-right text-xs leading-[1.05]',
                        m.repo ? 'text-accent font-medium group-hover:underline' : 'text-muted',
                      )}
                    >
                      {fullName(m)}
                    </span>
                  </div>
                </Mark>
              </li>
            ))}
          </ol>
        </div>
      </div>
      {tip && (
        <div
          aria-hidden
          className="panel pointer-events-none absolute z-10 w-64 -translate-x-1/2 -translate-y-full p-3.5 text-sm shadow-lg"
          style={{ left: tip.x, top: tip.y }}
        >
          <Details model={tip.model} fits={fits} />
        </div>
      )}
    </div>
  )
}

function Details({ model: m, fits }: { model: RankedModel; fits: Fits }) {
  const { prefs } = useUser()
  const tokens = nearestStop(contextStops(), useContextLength()[0])
  const best = fits?.get(m.id)
  const facts: [string, string][] = [['Rank', `#${m.rank}`]]
  if (m.coding != null) facts.push(['Coding', score(m.coding)])
  if (m.agentic != null) facts.push(['Agentic', score(m.agentic)])
  m.others.slice(0, 4).forEach((o) => facts.push([o.setting ? `Index at “${o.setting}”` : 'Index at default', score(o.score)]))
  return (
    <>
      <div className="flex items-start gap-2.5">
        <Logo org={m.logo_org} size={28} />
        <div className="min-w-0 grow">
          <p className="leading-tight font-semibold">{fullName(m)}</p>
          <p className="text-muted text-xs">{m.creator}</p>
        </div>
        <span className="text-lg leading-none font-semibold">{score(m.score)}</span>
      </div>
      <dl className="mt-2.5 space-y-0.5 text-xs">
        {facts.map(([k, v]) => (
          <div key={k} className="flex justify-between gap-3">
            <dt className="text-muted">{k}</dt>
            <dd className="font-medium tabular-nums">{v}</dd>
          </div>
        ))}
      </dl>
      {m.repo && fits && m.quants.length > 0 && (
        <p className="border-line mt-2.5 border-t pt-2.5 text-xs">
          {best ? (
            <><span className="font-mono font-semibold">{best.quant}</span>, {bytes(best.size)}. {fitLabel(best.fit, prefs)}</>
          ) : (
            m.context_length && m.context_length < tokens
              ? `Reads at most ${context(m.context_length)} tokens, less than the ${context(tokens)} you chose`
              : `Too big for your hardware at 4 bits or more with ${context(tokens)} context`
          )}
        </p>
      )}
      {m.repo && (
        <p className="text-accent mt-2.5 flex items-start gap-1.5 text-xs font-medium">
          <ArrowDownToLine size={13} className="mt-px shrink-0" /> <span className="min-w-0 break-words">{m.repo}</span>
        </p>
      )}
    </>
  )
}

/** The same chart on its side, for screens too narrow for a column per model. */
function Rows({ models, fits }: { models: RankedModel[]; fits: Fits }) {
  const top = Math.max(1, ...models.map((m) => m.score))
  return (
    <ol className="mt-5 space-y-1 @3xl:hidden">
      {models.map((m) => (
        <li key={m.id}>
          <Mark model={m} fits={fits} className="flex items-center gap-3 rounded-md py-1.5" style={barColors(m)}>
            <Logo org={m.logo_org} size={30} />
            <div className="min-w-0 grow">
              <div className="flex items-center gap-1.5 text-sm">
                <span className={cx('truncate', m.repo && 'text-accent font-medium')}>{fullName(m)}</span>
                {m.repo && <ArrowDownToLine size={13} className="text-accent shrink-0" />}
                {fits?.has(m.id) && <span className="text-muted ml-auto shrink-0 pl-1 font-mono text-xs">{fits.get(m.id)!.quant}</span>}
              </div>
              <div className="mt-1 flex items-center gap-2">
                <div className="grow">
                  <div className={cx(BAR, 'h-3 rounded-r')} style={{ width: `${(Math.max(0, m.score) / top) * 100}%` }} />
                </div>
                <span className="w-7 text-right text-sm font-semibold tabular-nums">{score(m.score)}</span>
              </div>
            </div>
          </Mark>
        </li>
      ))}
    </ol>
  )
}

function Table({ models, fits }: { models: RankedModel[]; fits: Fits }) {
  const coding = models.some((m) => m.coding != null)
  const agentic = models.some((m) => m.agentic != null)
  const number = (n: number | null) => <td className="px-3 py-2 text-right tabular-nums">{n == null ? '–' : score(n)}</td>
  return (
    <div className="mt-5 overflow-x-auto">
      <table className="w-full text-sm">
        <thead className="text-muted border-line border-b text-xs">
          <tr>
            <th className="py-2 pr-3 text-right font-medium">Rank</th>
            <th className="px-3 py-2 text-left font-medium">Model</th>
            <th className="px-3 py-2 text-right font-medium">Index</th>
            {coding && <th className="px-3 py-2 text-right font-medium">Coding</th>}
            {agentic && <th className="px-3 py-2 text-right font-medium">Agentic</th>}
            {fits && <th className="px-3 py-2 text-left font-medium">Best for you</th>}
            <th className="py-2 pl-3 text-left font-medium">Download</th>
          </tr>
        </thead>
        <tbody className="divide-line divide-y">
          {models.map((m) => (
            <tr key={m.id}>
              <td className="text-muted py-2 pr-3 text-right tabular-nums">{m.rank}</td>
              <td className="px-3 py-2">
                <div className="flex min-w-48 items-center gap-2.5">
                  <Logo org={m.logo_org} size={24} />
                  <div><span className="font-medium">{fullName(m)}</span> <span className="text-muted">{m.creator}</span></div>
                </div>
              </td>
              <td className="px-3 py-2 text-right font-semibold tabular-nums">{score(m.score)}</td>
              {coding && number(m.coding)}
              {agentic && number(m.agentic)}
              {fits && (
                <td className="px-3 py-2 whitespace-nowrap">
                  {fits.has(m.id) && (
                    <><span className="font-mono text-xs font-semibold">{fits.get(m.id)!.quant}</span> <span className="text-muted">{bytes(fits.get(m.id)!.size)}</span></>
                  )}
                </td>
              )}
              <td className="py-2 pl-3">{m.repo && <Link to={modelLink(m, fits)} className="text-accent underline">{m.repo}</Link>}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

// Choosing models ---------------------------------------------------------------------------------

function Picker({ models, limited, chart, shown, change, onClose }: {
  models: RankedModel[]
  limited: boolean
  chart: Chart
  shown: Set<string>
  change: (next: Chart) => void
  onClose: () => void
}) {
  const [text, setText] = useState('')
  const [only, setOnly] = useState<'all' | 'shown' | 'open'>('all')
  // The list under "On the chart" stays put while boxes are cleared, so a slip is easy to undo.
  const [kept, setKept] = useState(shown)
  const words = text.toLowerCase().split(/\s+/).filter(Boolean)
  const list = models.filter((m) => {
    if (only === 'open' ? !m.repo : only === 'shown' && !kept.has(m.id)) return false
    const all = `${fullName(m)} ${m.creator} ${m.repo ?? ''}`.toLowerCase()
    return words.every((w) => all.includes(w))
  })
  const allShown = list.length > 0 && list.every((m) => shown.has(m.id))
  const untouched = !chart.added.length && !chart.removed.length

  return (
    <Dialog title="Models on the chart" onClose={onClose}>
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-muted mr-1 text-sm">Start from</span>
        {BASES.map(([base, label]) => (
          <Chip
            key={base}
            on={chart.base === base && untouched}
            onClick={() => {
              const next = { ...chart, base, added: [], removed: [] }
              change(next)
              setKept(shownIds(next, models))
            }}
          >
            {label}
          </Chip>
        ))}
      </div>
      <div className="relative mt-4">
        <Search size={16} className="text-muted pointer-events-none absolute top-1/2 left-3 -translate-y-1/2" />
        <input
          type="search"
          value={text}
          onChange={(e) => setText(e.target.value)}
          aria-label="Find a model or maker"
          placeholder="Find a model or maker"
          className="field"
          style={{ paddingLeft: 36 }}
        />
      </div>
      <div className="mt-3 flex flex-wrap items-center gap-2">
        {([['all', 'All'], ['shown', 'On the chart'], ['open', 'Can download']] as const).map(([value, label]) => (
          <Chip key={value} on={only === value} onClick={() => { setOnly(value); setKept(shown) }}>{label}</Chip>
        ))}
        {words.length > 0 && list.length > 0 && (
          <button
            type="button"
            className="text-accent ml-auto text-sm font-medium"
            onClick={() => change(withModels(chart, models, list.map((m) => m.id), !allShown))}
          >
            {allShown ? 'Remove' : 'Add'} these {list.length}
          </button>
        )}
      </div>
      <ul className="border-line mt-3 h-[min(24rem,45dvh)] overflow-y-auto border-y py-1">
        {list.map((m) => (
          <li key={m.id}>
            <label className="hover:bg-sunken flex cursor-pointer items-center gap-3 rounded-md px-2 py-1.5 text-sm">
              <input
                type="checkbox"
                checked={shown.has(m.id)}
                onChange={(e) => change(withModels(chart, models, [m.id], e.target.checked))}
                className="accent-accent size-4 shrink-0"
              />
              <Logo org={m.logo_org} size={24} />
              <span className="min-w-0 grow">
                <span className="block truncate font-medium">{fullName(m)}</span>
                <span className="text-muted block truncate text-xs">{m.creator}</span>
              </span>
              {m.repo && <ArrowDownToLine size={15} className="text-accent shrink-0" aria-label="Can be downloaded" />}
              <span className="w-7 text-right font-semibold tabular-nums">{score(m.score)}</span>
            </label>
          </li>
        ))}
        {!list.length && <li className="text-muted px-2 py-10 text-center text-sm">No models match.</li>}
      </ul>
      <p className="text-muted mt-3 text-xs">
        {limited && 'Only models that fit your hardware are listed. '}
        {shown.size} on the chart, saved to your account.
        {chart.base !== 'none' && ` New models that reach the top ${TOP} join by themselves. Ones you removed stay off.`}
      </p>
    </Dialog>
  )
}

const Chip = ({ on, onClick, children }: { on: boolean; onClick: () => void; children: ReactNode }) => (
  <button
    type="button"
    aria-pressed={on}
    onClick={onClick}
    className={cx('h-8 rounded-full border px-3 text-sm font-medium', on ? 'bg-accent text-on-accent border-accent' : 'border-line hover:bg-sunken')}
  >
    {children}
  </button>
)
