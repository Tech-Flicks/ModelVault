import { useQuery } from '@tanstack/react-query'
import DOMPurify from 'dompurify'
import { ArrowDownToLine, Check, Clock, ExternalLink, Heart, Lock } from 'lucide-react'
import { marked } from 'marked'
import { type ReactNode, useEffect, useMemo, useState } from 'react'
import { Link, useNavigate, useParams, useSearchParams } from 'react-router'
import { api, type Companion, isActive, isScheduled, type Model, type ModelSummary, queryClient, type Scores, useDownloads, useLibrary, useStorage, useUser, type Variant } from '../api'
import { ContextSlider, contextStops, nearestStop, useContextLength } from '../context'
import { contextMemory, fit, fitLabel, memoryNeeded, quality, recommend } from '../fit'
import { ago, bytes, clock, context, count, params, score, task } from '../format'
import { StartLater } from '../later'
import { Button, cx, Empty, Logo, Problem, ScoreCredit, Spinner, useAction } from '../ui'
import { ModelCard } from './ModelHub'
import { SafetensorsPicker } from './Safetensors'

export function ModelPage() {
  const { owner, name } = useParams()
  const [url] = useSearchParams()
  const repo = `${owner}/${name}`
  const rev = url.get('rev') ?? 'main'
  const { data: m, error, refetch } = useQuery({
    queryKey: ['model', repo, rev],
    queryFn: () => api<Model>(`/hub/models/${repo}?revision=${encodeURIComponent(rev)}`),
    staleTime: 120_000,
  })
  if (error) return <Problem error={error} retry={refetch} />
  if (!m) return <Spinner label="Reading the model page" />

  return (
    <article>
      <header className="flex items-start gap-4 sm:gap-5">
        <Logo org={m.logo_org} size={72} />
        <div className="min-w-0">
          <h1 className="text-2xl font-semibold tracking-tight break-words sm:text-3xl">{m.name}</h1>
          <p className="text-muted mt-1 text-sm">
            by <Link to={`/?author=${m.owner}`} className="text-ink hover:underline">{m.owner}</Link>
            {m.base_model && <>, based on <Link to={`/m/${m.base_model}`} className="text-ink hover:underline">{m.base_model}</Link></>}
          </p>
        </div>
      </header>

      <dl className="mt-6 flex flex-wrap gap-x-8 gap-y-3">
        <Fact label="Downloads, 30 days"><ArrowDownToLine size={15} />{count(m.downloads)}</Fact>
        <Fact label="Likes"><Heart size={15} />{count(m.likes)}</Fact>
        {m.params && <Fact label="Parameters">{params(m.params)}</Fact>}
        {m.context_length && <Fact label="Context">{context(m.context_length)}</Fact>}
        {m.architecture && <Fact label="Architecture">{m.architecture}</Fact>}
        {m.task && <Fact label="Type">{task(m.task)}</Fact>}
        {m.license && <Fact label="License">{m.license}</Fact>}
        {m.updated_at && <Fact label="Updated">{ago(m.updated_at)}</Fact>}
      </dl>

      {m.aa && <Intelligence scores={m.aa} />}

      {m.gated && (
        <p className="panel mt-6 flex items-start gap-3 p-4 text-sm">
          <Lock size={16} className="text-warn mt-0.5 shrink-0" />
          <span>
            You have to accept this model's terms before you can download it.{' '}
            <a href={m.url} target="_blank" rel="noreferrer" className="text-accent underline">Accept them on Hugging Face</a>, and
            make sure your access token is saved in Settings.
          </span>
        </p>
      )}

      <Files model={m} rev={rev} wanted={{ file: url.get('file'), quant: url.get('quant') }} />
      <Readme model={m} rev={rev} />
    </article>
  )
}

interface Wanted { file: string | null; quant: string | null }

function Files({ model, rev, wanted }: { model: Model; rev: string; wanted: Wanted }) {
  const gguf = useMemo(() => ({ ...model, variants: model.variants.filter((v) => v.format === 'gguf') }), [model])
  const tensors = useMemo(() => model.variants.filter((v) => v.format !== 'gguf'), [model])
  return (
    <>
      {gguf.variants.length > 0 && <QuantPicker model={gguf} rev={rev} wanted={wanted} />}
      {tensors.length > 0 && <SafetensorsPicker model={model} variants={tensors} rev={rev} file={wanted.file} />}
      {!gguf.variants.length && <Quantizations repo={model.id} optional={tensors.length > 0} />}
    </>
  )
}

const Fact = ({ label, children }: { label: string; children: ReactNode }) => (
  <div>
    <dt className="text-muted text-xs">{label}</dt>
    <dd className="mt-0.5 flex items-center gap-1.5 font-semibold">{children}</dd>
  </div>
)

function Intelligence({ scores: s }: { scores: Scores }) {
  return (
    <section className="panel mt-6 p-4" aria-label="Intelligence scores">
      <dl className="flex flex-wrap gap-x-8 gap-y-3">
        <Fact label="Intelligence Index">{score(s.score)}</Fact>
        {s.rank && <Fact label="Rank">#{s.rank} <span className="text-muted font-normal">of {s.ranked}</span></Fact>}
        {s.coding != null && <Fact label="Coding">{score(s.coding)}</Fact>}
        {s.agentic != null && <Fact label="Agentic">{score(s.agentic)}</Fact>}
        {s.others.map((o, i) => <Fact key={i} label={o.setting ? `Index, “${o.setting}”` : 'Index, default'}>{score(o.score)}</Fact>)}
      </dl>
      <p className="text-muted mt-3 text-xs">
        By <ScoreCredit slug={s.slug} /> for the original {s.name}{s.setting && `, tested on the setting “${s.setting}”`}. Smaller quants can perform worse.
      </p>
    </section>
  )
}

/** The base repository has no GGUF files, so offer the ones people made from it. */
function Quantizations({ repo, optional }: { repo: string; optional: boolean }) {
  const { data, error, refetch } = useQuery({
    queryKey: ['quantizations', repo],
    queryFn: () => api<ModelSummary[]>(`/hub/models/${repo}/quantizations`),
  })
  if (optional && !data?.length) return null
  return (
    <section className="mt-8">
      <h2 className="text-lg font-semibold">GGUF versions of this model</h2>
      <p className="text-muted mt-1 mb-4 text-sm">{optional ? 'For llama.cpp, Ollama and LM Studio.' : 'This repository has no files ModelVault can download.'} These were made from it.</p>
      {error ? <Problem error={error} retry={refetch} /> : !data ? <Spinner /> : !data.length ? (
        <Empty title="Nobody has published a GGUF version yet" />
      ) : (
        <ul className="grid gap-3 lg:grid-cols-2">{data.map((m) => <ModelCard key={m.id} model={m} />)}</ul>
      )}
    </section>
  )
}

const TONE = { gpu: 'bg-accent', split: 'bg-warn', none: 'bg-bad', unknown: 'bg-accent' }

function QuantPicker({ model, rev, wanted }: { model: Model; rev: string; wanted: Wanted }) {
  const { prefs } = useUser()
  const navigate = useNavigate()
  const { busy, run } = useAction()
  const library = useLibrary().data
  const jobs = useDownloads().data
  const free = useStorage().data?.free
  // The projector is loaded next to the model, so it counts towards the memory a quant needs.
  const projector = model.companions.filter((c) => c.kind === 'vision' && model.default_companions.includes(c.key)).reduce((n, c) => n + c.size, 0)
  const [wantedContext, setContext] = useContextLength()
  const stops = useMemo(() => contextStops(model.context_length), [model])
  const tokens = nearestStop(stops, wantedContext)
  const load = useMemo(() => ({ context: contextMemory(model.memory, tokens), projector }), [model, tokens, projector])
  const best = useMemo(() => recommend(model.variants, load, prefs), [model, load, prefs])

  const linked = useMemo(
    () =>
      model.variants.find((v) => wanted.file && v.files.some((f) => f.path === wanted.file)) ??
      model.variants.find((v) => wanted.quant && v.quant === wanted.quant) ??
      model.variants.find((v) => wanted.quant && v.quant?.endsWith(wanted.quant)),
    [model, wanted.file, wanted.quant],
  )
  const [picked, setPicked] = useState<Set<string>>(new Set())
  const [extras, setExtras] = useState<Set<string>>(new Set())
  // The selection follows the best pick until someone makes their own.
  const [own, setOwn] = useState(false)
  useEffect(() => {
    setOwn(false)
    setExtras(new Set(model.default_companions))
  }, [model, linked])
  useEffect(() => {
    if (own) return
    const first = linked ?? best
    setPicked(new Set(first ? [first.key] : []))
  }, [own, linked, best])

  const state = (v: Variant) => {
    if (library?.some((i) => i.key === `${model.id}/${v.key}` && i.complete && !i.downloading)) return 'saved'
    const job = jobs?.find((j) => j.repo === model.id && (isActive(j) || j.status === 'paused') && j.files[0].path === v.files[0].path)
    return job ? (isScheduled(job) ? 'scheduled' : 'busy') : null
  }
  const toggle = (set: Set<string>, key: string) => {
    const next = new Set(set)
    next.delete(key) || next.add(key)
    return next
  }

  const chosen = model.variants.filter((v) => picked.has(v.key))
  // Quants can share a table as one of their parts. llama.cpp reads it from disk, so it is left out of the memory estimate.
  const tables = model.variants.some((v) => v.table_part) ? model.companions.filter((c) => c.kind === 'table') : []
  const optional = model.companions.filter((c) => !tables.includes(c))
  const onNas = (c: Companion) => !!library?.some((i) => i.repo === model.id && i.files.some((f) => f.size === c.size))
  const table = chosen.some((v) => v.table_part) ? tables.find((c) => extras.has(c.key)) : undefined
  const pickTable = (key: string) => setExtras(new Set([...[...extras].filter((k) => !tables.some((c) => c.key === k)), key]))
  const extra = optional.filter((c) => extras.has(c.key))
  const total = [...chosen, ...extra, ...(table && !onNas(table) ? [table] : [])].reduce((n, v) => n + v.size, 0)
  const vram = (prefs.vram_gb ?? 0) * 1e9
  // Full-precision files would squash every other bar, so the scale stops a little above 8-bit.
  const usual = model.variants.filter((v) => (v.bits ?? 0) <= 8)
  const scale = Math.max(...(usual.length ? usual : model.variants).map((v) => memoryNeeded(v.size, load)), 1) * 1.05

  const [later, setLater] = useState(false)
  const start = (start_at?: number) =>
    run(async () => {
      await api('/downloads', 'POST', { repo: model.id, revision: rev, variants: [...picked], companions: [...extras], start_at })
      queryClient.invalidateQueries({ queryKey: ['downloads'] })
      navigate('/downloads')
    }, start_at ? `Starts ${clock(start_at)}` : 'Added to downloads')

  return (
    <section className="mt-8" aria-labelledby="quants">
      <div className="mb-3 flex flex-wrap items-baseline gap-x-4 gap-y-1">
        <h2 id="quants" className="grow text-lg font-semibold">Choose a quant</h2>
        <p className="text-muted text-sm">
          {vram || prefs.ram_gb ? (
            <>
              {vram ? `${prefs.vram_gb} GB GPU` : 'No GPU'}{prefs.ram_gb ? `, ${prefs.ram_gb} GB RAM` : ''}.{' '}
              <Link to="/settings" className="text-accent underline">Change</Link>
            </>
          ) : (
            <><Link to="/settings" className="text-accent underline">Add your GPU and RAM</Link> to see what fits.</>
          )}
        </p>
      </div>

      <div className="panel overflow-hidden">
        <div className="border-line grid items-center gap-x-8 gap-y-3 border-b px-4 py-3 sm:grid-cols-[16rem_1fr]">
          <p className="text-sm">
            <span className="font-medium">Context length: {context(tokens)} tokens</span>
            <span className="text-muted block text-xs">
              How much text it can keep in mind. Takes about {bytes(load.context)} of memory{!model.memory && ', a guess because its file could not be read'}.
            </span>
          </p>
          <div className="px-2"><ContextSlider value={tokens} stops={stops} onChange={setContext} /></div>
        </div>
        <ul className="divide-line divide-y">
          {model.variants.map((v) => {
            const f = fit(v.size, load, prefs)
            const has = state(v)
            const on = picked.has(v.key)
            const need = memoryNeeded(v.size, load)
            const note = !v.complete
              ? `Only ${v.files.length} of ${v.shards} parts are uploaded`
              : [quality(v.bits), v.shards > 1 && `${v.shards} files`].filter(Boolean).join(' · ') || v.name
            return (
              <li key={v.key}>
                <label
                  className={cx(
                    'grid cursor-pointer grid-cols-[auto_1fr_auto] items-center gap-x-4 gap-y-1 px-4 py-2.5 sm:grid-cols-[auto_13rem_1fr_5rem_9rem]',
                    on ? 'bg-sunken' : 'hover:bg-sunken/50',
                    !v.complete && 'cursor-not-allowed opacity-50',
                  )}
                >
                  <input type="checkbox" className="accent-accent size-4" checked={on} disabled={!v.complete} onChange={() => {
                      setOwn(true)
                      setPicked(toggle(picked, v.key))
                    }} />
                  <span className="min-w-0">
                    <span className="flex items-center gap-2">
                      <span className="truncate font-mono text-sm font-semibold" title={v.name}>{v.quant ?? v.name}</span>
                      {v === best && <span className="bg-accent text-on-accent rounded px-1.5 text-xs leading-5 font-medium">Best pick</span>}
                    </span>
                    <span className="text-muted block truncate text-xs" title={v.name}>{note}</span>
                  </span>
                  <span className="relative hidden h-7 sm:block" title={`Needs about ${bytes(need)} of memory, ${bytes(load.context)} of it for the context`}>
                    <span className={cx('absolute top-2.5 left-0 h-2 rounded-sm', TONE[f])} style={{ width: `${Math.min(100, (need / scale) * 100)}%` }} />
                    {vram > 0 && vram < scale && (
                      <span className="border-ink absolute -inset-y-2.5 border-l border-dashed opacity-40" style={{ left: `${(vram / scale) * 100}%` }} />
                    )}
                  </span>
                  <span className="text-right text-sm font-medium">{bytes(v.size)}</span>
                  <span className="col-span-2 col-start-2 text-xs sm:col-span-1 sm:col-start-auto sm:text-right">
                    {has === 'saved' ? (
                      <span className="text-accent inline-flex items-center gap-1 font-medium"><Check size={14} />In your library</span>
                    ) : has === 'busy' ? (
                      <span className="font-medium">Downloading</span>
                    ) : has === 'scheduled' ? (
                      <span className="font-medium">Scheduled</span>
                    ) : (
                      <span className={f === 'none' ? 'text-bad' : f === 'split' ? 'text-warn' : 'text-muted'}>{fitLabel(f, prefs)}</span>
                    )}
                  </span>
                </label>
              </li>
            )
          })}
        </ul>

        {tables.length > 0 && (
          <fieldset className="border-line border-t px-4 py-3">
            <legend className="sr-only">Shared part</legend>
            <p className="text-sm font-medium">Shared part, added to every quant</p>
            <p className="text-muted mb-2 text-xs">
              This model needs an n-gram table. It is read from disk and does not use GPU memory. All quants with the same table share one download.
            </p>
            <div className="flex flex-wrap gap-x-6 gap-y-2">
              {tables.map((c) => (
                <label key={c.key} className="flex cursor-pointer items-center gap-2 text-sm">
                  <input type="radio" name="table" className="accent-accent size-4" checked={extras.has(c.key)} onChange={() => pickTable(c.key)} />
                  {model.default_companions.includes(c.key) ? 'Original precision' : 'Smaller'}
                  <span className="text-muted font-mono text-xs">{c.quant ?? c.name} · {bytes(c.size)}{onNas(c) && ' · already on your NAS'}</span>
                </label>
              ))}
            </div>
          </fieldset>
        )}

        {optional.length > 0 && (
          <fieldset className="border-line border-t px-4 py-3">
            <legend className="sr-only">Extra files</legend>
            <p className="mb-2 text-sm font-medium">Extra files for this model</p>
            <div className="flex flex-wrap gap-x-6 gap-y-2">
              {optional.map((c) => (
                <label key={c.key} className="flex cursor-pointer items-center gap-2 text-sm">
                  <input type="checkbox" className="accent-accent size-4" checked={extras.has(c.key)} disabled={!c.complete} onChange={() => setExtras(toggle(extras, c.key))} />
                  {{ vision: 'Image input', draft: 'Draft head for faster output', table: 'N-gram table' }[c.kind]}
                  <span className="text-muted font-mono text-xs">{c.quant ?? c.name} · {bytes(c.size)}</span>
                </label>
              ))}
            </div>
          </fieldset>
        )}

        <div className="border-line bg-surface sticky bottom-16 flex flex-wrap items-center gap-3 border-t px-4 py-3 md:bottom-0">
          <p className="grow text-sm">
            {chosen.length ? (
              <>
                <span className="font-mono font-semibold">{chosen.map((v) => v.quant ?? v.name).join(', ')}</span>
                {table && ' + shared part'}
                {extra.length > 0 && ` + ${extra.length} extra ${extra.length > 1 ? 'files' : 'file'}`}, {bytes(total)}
                {free !== undefined && total > free && <span className="text-bad"> (only {bytes(free)} free)</span>}
              </>
            ) : (
              <span className="text-muted">Select at least one quant.</span>
            )}
          </p>
          <div className="ml-auto flex flex-wrap gap-3">
            <Button disabled={busy || !chosen.length} icon={<Clock size={16} />} onClick={() => setLater(true)}>Start later</Button>
            <Button look="primary" busy={busy} disabled={!chosen.length} icon={<ArrowDownToLine size={16} />} onClick={() => start()}>
              Download to NAS
            </Button>
          </div>
          {later && <StartLater busy={busy} onClose={() => setLater(false)} onPick={start} />}
        </div>
      </div>
    </section>
  )
}

function Readme({ model, rev }: { model: Model; rev: string }) {
  const { data } = useQuery({
    queryKey: ['readme', model.id],
    queryFn: () => api<{ markdown: string }>(`/hub/models/${model.id}/readme`),
    staleTime: 600_000,
  })
  const html = useMemo(() => {
    if (!data?.markdown) return ''
    const clean = DOMPurify.sanitize(marked.parse(data.markdown, { async: false }), {
      FORBID_TAGS: ['style', 'form', 'input', 'button', 'iframe'],
      FORBID_ATTR: ['style', 'class', 'id'],
    })
    const doc = new DOMParser().parseFromString(clean, 'text/html')
    // Relative addresses in a model card mean files in its repository.
    for (const a of doc.querySelectorAll('a[href]')) {
      const href = a.getAttribute('href')!
      if (href.startsWith('#')) a.removeAttribute('href')
      else a.setAttribute('href', new URL(href, `${model.url}/blob/${rev}/`).href)
      a.setAttribute('target', '_blank')
      a.setAttribute('rel', 'noreferrer')
    }
    for (const el of doc.querySelectorAll('[src]')) {
      el.setAttribute('src', new URL(el.getAttribute('src')!, `${model.url}/resolve/${rev}/`).href)
      el.setAttribute('loading', 'lazy')
    }
    return doc.body.innerHTML
  }, [data, model.url, rev])
  if (data && !html) return null
  return (
    <section className="mt-10">
      <div className="border-line mb-5 flex items-center border-b pb-3">
        <h2 className="grow text-lg font-semibold">About this model</h2>
        <a href={model.url} target="_blank" rel="noreferrer" className="text-accent inline-flex items-center gap-1.5 text-sm font-medium">
          Hugging Face <ExternalLink size={14} />
        </a>
      </div>
      {data ? <div className="readme" dangerouslySetInnerHTML={{ __html: html }} /> : <Spinner label="Loading the model card" />}
    </section>
  )
}
