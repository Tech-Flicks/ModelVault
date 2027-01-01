import { useInfiniteQuery } from '@tanstack/react-query'
import { ArrowDownToLine, Gauge, Heart, Lock, Search } from 'lucide-react'
import { type FormEvent, useEffect, useState } from 'react'
import { Link, useNavigate, useSearchParams } from 'react-router'
import { api, type ModelSummary, useLibrary, useScores } from '../api'
import { ago, count, params, score, task } from '../format'
import { Button, cx, Empty, Logo, Problem, ScoreCredit, Spinner, useToast } from '../ui'

interface Match {
  repo: string
  revision: string
  path: string | null
  quant: string | null
}

const SORTS = [
  ['trending', 'Trending'],
  ['downloads', 'Most downloaded'],
  ['likes', 'Most liked'],
  ['updated', 'Recently updated'],
  ['new', 'Newest'],
]
const FORMATS = [
  ['gguf', 'GGUF'],
  ['safetensors', 'Safetensors'],
]
const BY_SCORE = ['score', 'Highest intelligence score']
const SIZES = [
  ['', 'Any size'],
  ['max:4B', 'Up to 4B'],
  ['min:4B,max:10B', '4B to 10B'],
  ['min:10B,max:35B', '10B to 35B'],
  ['min:35B,max:120B', '35B to 120B'],
  ['min:120B', 'Over 120B'],
]
const TASKS = [
  ['', 'Any type'],
  ['text-generation', 'Text'],
  ['image-text-to-text', 'Vision'],
  ['any-to-any', 'Any to any'],
  ['feature-extraction', 'Embeddings'],
  ['automatic-speech-recognition', 'Speech to text'],
  ['text-to-speech', 'Text to speech'],
  ['text-to-image', 'Image generation'],
  ['image-to-image', 'Image editing'],
  ['text-to-video', 'Video generation'],
  ['image-to-video', 'Image to video'],
]

/** Anything with a slash may be a link or a repository name rather than a search. */
const couldBeLink = (text: string) => text.includes('/')

export function ModelHub() {
  const [url, setUrl] = useSearchParams()
  const navigate = useNavigate()
  const toast = useToast()
  const q = url.get('q') ?? ''
  const scores = useScores().data
  const usual = q ? 'downloads' : 'trending'
  const asked = url.get('sort') ?? usual
  // A bookmarked sort may outlive the key it needs.
  const wanted = url.get('format') ?? localStorage.getItem('format')
  const format = wanted === 'safetensors' ? wanted : 'gguf'
  // Ranked models are looked up by their GGUF versions.
  const sort = asked === 'score' && (format !== 'gguf' || (scores && !scores.enabled)) ? usual : asked
  const size = url.get('size') ?? ''
  const kind = url.get('task') ?? ''
  const author = url.get('author') ?? ''
  const [text, setText] = useState(q)
  useEffect(() => setText(q), [q])

  const set = (key: string, value: string) =>
    setUrl((old) => {
      value ? old.set(key, value) : old.delete(key)
      return old
    })

  async function submit(e: FormEvent) {
    e.preventDefault()
    const value = text.trim()
    if (couldBeLink(value)) {
      try {
        const { match } = await api<{ match: Match | null }>(`/hub/resolve?text=${encodeURIComponent(value)}`)
        if (match) {
          const extra = new URLSearchParams()
          if (match.revision !== 'main') extra.set('rev', match.revision)
          if (match.path) extra.set('file', match.path)
          if (match.quant) extra.set('quant', match.quant)
          return navigate(`/m/${match.repo}?${extra}`)
        }
      } catch (e) {
        return toast((e as Error).message, true)
      }
      if (value.includes('://')) return toast('That is not a link to a Hugging Face model.', true)
    }
    set('q', value)
  }

  const results = useInfiniteQuery({
    queryKey: ['search', format, q, sort, size, kind, author],
    queryFn: ({ pageParam }) =>
      api<{ models: ModelSummary[]; cursor: string | null }>(
        `/hub/search?${new URLSearchParams({ format, q, sort, size, task: kind, author, cursor: pageParam })}`,
      ),
    initialPageParam: '',
    getNextPageParam: (last) => last.cursor,
    staleTime: 60_000,
  })
  const models = results.data?.pages.flatMap((p) => p.models) ?? []
  const owned = new Set(useLibrary().data?.map((i) => i.repo ?? i.repo_guess))

  return (
    <>
      <form onSubmit={submit} role="search" className="flex gap-2">
        <div className="relative grow">
          <Search size={20} className="text-muted pointer-events-none absolute top-1/2 left-4 -translate-y-1/2" />
          <input
            type="search"
            value={text}
            onChange={(e) => {
              setText(e.target.value)
              if (!e.target.value) set('q', '')
            }}
            aria-label="Search Hugging Face or paste a link"
            placeholder="Search models, or paste a Hugging Face link"
            className="border-line bg-surface placeholder:text-muted h-13 w-full rounded-lg border pr-4 pl-12 text-base"
          />
        </div>
        <Button type="submit" look="primary" className="h-13 px-5">{couldBeLink(text) ? 'Open' : 'Search'}</Button>
      </form>

      <div className="mt-4 mb-6 flex flex-wrap items-center gap-2">
        <Pick label="Format" value={format} options={FORMATS} onChange={(v) => { localStorage.setItem('format', v); set('format', v) }} />
        <Pick label="Sort" value={sort} options={format === 'gguf' && (scores?.enabled || sort === 'score') ? [...SORTS, BY_SCORE] : SORTS} onChange={(v) => set('sort', v)} />
        <Pick label="Model size" value={size} options={SIZES} onChange={(v) => set('size', v)} />
        <Pick label="Type" value={kind} options={TASKS} onChange={(v) => set('task', v)} />
        {author && <Button onClick={() => set('author', '')}>By {author} ✕</Button>}
      </div>

      {format === 'safetensors' && (
        <p className="text-muted mb-4 text-sm">For vLLM, Transformers and ComfyUI. Choose GGUF for llama.cpp, Ollama and LM Studio.</p>
      )}
      {sort === 'score' && (
        <p className="text-muted mb-4 text-sm">
          {q || author
            ? 'Only models with a score are listed.'
            : 'The most downloaded GGUF version of each ranked model. Models without a score are not listed.'}
        </p>
      )}

      {results.isPending ? (
        <Spinner label="Asking Hugging Face" />
      ) : results.isError && !models.length ? (
        <Problem error={results.error} retry={results.refetch} />
      ) : !models.length && sort === 'score' ? (
        !results.hasNextPage && (
          <Empty title="No scored models match">
            {scores?.models === 0 ? 'The scores have not been loaded yet. Try again in a minute.' : 'Try another sort order to see models without a score.'}
          </Empty>
        )
      ) : !models.length ? (
        <Empty title={`No ${format === 'gguf' ? 'GGUF' : 'safetensors'} models match`}>Try fewer words, or widen the size and type filters.</Empty>
      ) : (
        <ul className="grid gap-3 lg:grid-cols-2">
          {models.map((m) => <ModelCard key={m.id} model={m} owned={owned.has(m.id)} />)}
        </ul>
      )}
      {results.hasNextPage && (
        <div className="mt-6 text-center">
          <Button busy={results.isFetchingNextPage} onClick={() => results.fetchNextPage()}>Show more</Button>
        </div>
      )}
      {models.some((m) => m.aa) && (
        <p className="text-muted mt-6 text-xs">
          Intelligence scores and ranks by <ScoreCredit />. They are for the original model. Smaller quants can perform worse.
        </p>
      )}
    </>
  )
}

const Pick = ({ label, value, options, onChange }: { label: string; value: string; options: string[][]; onChange: (v: string) => void }) => (
  <select
    aria-label={label}
    value={value}
    onChange={(e) => onChange(e.target.value)}
    className={cx('border-line bg-surface h-9 rounded-md border px-2.5 text-sm font-medium', !value && 'text-muted')}
  >
    {options.map(([v, name]) => <option key={v} value={v}>{name}</option>)}
  </select>
)

export function ModelCard({ model: m, owned }: { model: ModelSummary; owned?: boolean }) {
  const facts = [params(m.params), m.task && task(m.task), m.updated_at && ago(m.updated_at)].filter(Boolean)
  return (
    <li className="panel hover:border-muted relative flex items-start gap-4 p-4 transition-colors">
      <Logo org={m.logo_org} size={44} />
      <div className="min-w-0 grow">
        <h3 className="truncate font-semibold">
          <Link to={`/m/${m.id}`} title={m.id} className="after:absolute after:inset-0">{m.name}</Link>
        </h3>
        <p className="text-muted truncate text-sm">
          {m.owner}
          {owned && <span className="text-accent font-medium"> · In your library</span>}
        </p>
        <p className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-sm">
          {m.aa && (
            <span
              className="flex items-center gap-1.5 font-semibold"
              title={`Artificial Analysis Intelligence Index of ${m.aa.name}${m.aa.setting ? ` (${m.aa.setting})` : ''}`}
            >
              <Gauge size={14} className="text-accent" />
              {score(m.aa.score)}
              {m.aa.rank && <span className="text-muted font-normal">#{m.aa.rank}</span>}
            </span>
          )}
          <span className="flex items-center gap-1.5" title="Downloads in the last 30 days"><ArrowDownToLine size={14} className="text-muted" />{count(m.downloads)}</span>
          <span className="flex items-center gap-1.5" title="Likes"><Heart size={14} className="text-muted" />{count(m.likes)}</span>
          <span className="text-muted">{facts.join(' · ')}</span>
          {m.gated && <span className="text-warn flex items-center gap-1"><Lock size={13} />Gated</span>}
        </p>
      </div>
    </li>
  )
}
