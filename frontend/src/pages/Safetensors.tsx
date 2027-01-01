import { ArrowDownToLine, Check, Clock } from 'lucide-react'
import { type ReactNode, useEffect, useMemo, useState } from 'react'
import { useNavigate } from 'react-router'
import { api, isActive, isScheduled, type LibraryItem, type Model, queryClient, useDownloads, useLibrary, useStorage, useUser, type Variant } from '../api'
import { contextStops, nearestStop, useContextLength } from '../context'
import { contextMemory, fit } from '../fit'
import { bytes, clock, quoted } from '../format'
import { StartLater } from '../later'
import { Button, cx, Dialog, Field, useAction } from '../ui'

/** ComfyUI's model folders, in words. */
const PARTS: Record<string, string> = {
  checkpoints: 'Checkpoint',
  diffusion_models: 'Diffusion model',
  text_encoders: 'Text encoder',
  vae: 'VAE',
  loras: 'LoRA',
  controlnet: 'ControlNet',
  clip_vision: 'Image encoder',
  audio_encoders: 'Audio encoder',
  upscale_models: 'Upscaler',
  latent_upscale_models: 'Latent upscaler',
  embeddings: 'Embedding',
  model_patches: 'Model patch',
  style_models: 'Style model',
}
export const partName = (part: string | null | undefined) => (part && PARTS[part]) || null

const ABOUT: Record<string, string> = {
  model: 'Complete model for vLLM and Transformers',
  mistral: "Mistral's own file format, for vLLM",
  pipeline: 'Complete pipeline for Diffusers',
  adapter: 'Adapter, needs the model it was trained on',
}

/** Long lists, such as a collection of ComfyUI files, get a filter. */
const MANY = 12

export function SafetensorsPicker({ model, variants, rev, file }: { model: Model; variants: Variant[]; rev: string; file: string | null }) {
  const { prefs } = useUser()
  const navigate = useNavigate()
  const { busy, run } = useAction()
  const library = useLibrary().data
  const jobs = useDownloads().data
  const free = useStorage().data?.free
  // The length chosen for GGUF models counts here too. The shape is not known, so this is a guess.
  const tokens = nearestStop(contextStops(model.context_length), useContextLength()[0])
  const [filter, setFilter] = useState('')
  const [later, setLater] = useState(false)
  const first = useMemo(() => variants.find((v) => file && v.files.some((f) => f.path === file)) ?? variants.find((v) => v.format === 'folder' && v.complete), [variants, file])
  const [picked, setPicked] = useState<ReadonlySet<string>>(new Set())
  useEffect(() => setPicked(new Set(first?.complete ? [first.key] : [])), [first])

  const state = (v: Variant) => {
    if (library?.some((i) => i.key === `${model.id}/${v.key}` && i.complete && !i.downloading)) return 'In your library'
    const job = jobs?.find((j) => j.repo === model.id && (isActive(j) || j.status === 'paused') && j.files[0].path === v.files[0].path)
    return job ? (isScheduled(job) ? 'Scheduled' : 'Downloading') : null
  }
  const toggle = (key: string) => {
    const next = new Set(picked)
    next.delete(key) || next.add(key)
    setPicked(next)
  }

  const chosen = variants.filter((v) => picked.has(v.key))
  // Two precisions of a pipeline share files, which are downloaded once.
  const total = [...new Map(chosen.flatMap((v) => v.files).map((f) => [f.path, f.size])).values()].reduce((n, s) => n + s, 0)
  const shown = variants.filter((v) => v.key.toLowerCase().includes(filter.toLowerCase()))
  const groups: [string, string, Variant[]][] = [
    ['Complete models', '', shown.filter((v) => v.format === 'folder')],
    ['Single files', 'For ComfyUI and similar programs. Pick the parts your workflow asks for.', shown.filter((v) => v.format === 'file')],
  ]

  const start = (start_at?: number) =>
    run(async () => {
      await api('/downloads', 'POST', { repo: model.id, revision: rev, variants: [...picked], companions: [], start_at })
      queryClient.invalidateQueries({ queryKey: ['downloads'] })
      navigate('/downloads')
    }, start_at ? `Starts ${clock(start_at)}` : 'Added to downloads')

  return (
    <section className="mt-8" aria-labelledby="safetensors">
      <div className="mb-3 flex flex-wrap items-center gap-x-4 gap-y-2">
        <h2 id="safetensors" className="grow text-lg font-semibold">Safetensors files</h2>
        {variants.length > MANY && (
          <input type="search" aria-label="Filter the files" placeholder="Filter" value={filter} onChange={(e) => setFilter(e.target.value)} className="field h-9 w-48" />
        )}
      </div>
      <div className="panel overflow-hidden">
        {groups.map(([title, about, list]) => list.length > 0 && (
          <div key={title} className="border-line not-first:border-t">
            <div className="px-4 pt-3 pb-1.5">
              <h3 className="text-sm font-medium">{title}</h3>
              {about && <p className="text-muted text-xs">{about}</p>}
            </div>
            <ul className="divide-line divide-y">
              {list.map((v) => {
                const on = picked.has(v.key)
                const has = state(v)
                const whole = v.format === 'folder'
                const folder = v.root && `${v.root}/`
                const note = !v.complete
                  ? `Some parts are not uploaded (${v.weights} of ${v.shards} are)`
                  : whole
                    ? [ABOUT[v.kind ?? 'model'], `${v.files.length} files`].join(' · ')
                    : [partName(v.part), v.shards > 1 && `${v.shards} files`, folder].filter(Boolean).join(' · ')
                // Parts of a workflow are loaded in turn, so only what fills the GPU by itself is compared.
                const main = v.kind === 'model' || v.kind === 'mistral' || v.part === 'diffusion_models' || v.part === 'checkpoints'
                const fits = main && prefs.vram_gb ? fit(v.size, { context: whole ? contextMemory(null, tokens) : 0, projector: 0 }, prefs) === 'gpu' : null
                return (
                  <li key={v.key}>
                    <label
                      className={cx(
                        'grid cursor-pointer grid-cols-[auto_1fr_auto] items-center gap-x-4 gap-y-1 px-4 py-2.5 sm:grid-cols-[auto_1fr_5rem_9rem]',
                        on ? 'bg-sunken' : 'hover:bg-sunken/50',
                        !v.complete && 'cursor-not-allowed opacity-50',
                      )}
                    >
                      <input type="checkbox" className="accent-accent size-4" checked={on} disabled={!v.complete} onChange={() => toggle(v.key)} />
                      <span className="min-w-0">
                        <span className="block font-mono text-sm font-semibold break-all">{whole && v.root ? `${v.root} ${v.label === v.name ? '' : v.label}` : v.label}</span>
                        {note && <span className="text-muted block text-xs break-words">{note}</span>}
                      </span>
                      <span className="text-right text-sm font-medium">{bytes(v.size)}</span>
                      <span className="col-span-2 col-start-2 text-xs sm:col-span-1 sm:col-start-auto sm:text-right">
                        {has ? (
                          <span className={cx('inline-flex items-center gap-1 font-medium', has === 'In your library' && 'text-accent')}>
                            {has === 'In your library' && <Check size={14} />}{has}
                          </span>
                        ) : fits !== null && (
                          <span className={fits ? 'text-muted' : 'text-warn'}>{fits ? 'Fits your GPU' : 'Larger than your GPU'}</span>
                        )}
                      </span>
                    </label>
                  </li>
                )
              })}
            </ul>
          </div>
        ))}
        {!shown.length && <p className="text-muted p-4 text-sm">Nothing matches “{filter}”.</p>}
        <div className="border-line bg-surface sticky bottom-16 flex flex-wrap items-center gap-3 border-t px-4 py-3 md:bottom-0">
          <p className="min-w-0 grow basis-40 text-sm">
            {chosen.length ? (
              <>
                <span className="font-mono font-semibold break-all">{chosen.length > 2 ? `${chosen.length} selected` : chosen.map((v) => v.label).join(', ')}</span>, {bytes(total)}
                {free !== undefined && total > free && <span className="text-bad"> (only {bytes(free)} free)</span>}
              </>
            ) : (
              <span className="text-muted">Select what to download.</span>
            )}
          </p>
          <div className="ml-auto flex gap-3">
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

/** One entry that covers every single file in the library, so it has to be pasted again only for new folders. */
function comfyPaths(base: string, items: LibraryItem[]): string {
  const folders = new Map<string, Set<string>>()
  for (const i of items) {
    if (i.format !== 'file') continue
    const part = i.part ?? 'checkpoints'
    folders.set(part, (folders.get(part) ?? new Set()).add(i.root || '.'))
  }
  const lines = [...folders].sort().map(([part, dirs]) => `  ${part}: |\n${[...dirs].sort().map((d) => `    ${d}`).join('\n')}`)
  return `modelvault:\n  base_path: ${JSON.stringify(base.replaceAll('\\', '/'))}\n${lines.join('\n')}`
}

export function RunSafetensors({ item, root, setRoot, onClose, snippet: Snippet }: {
  item: LibraryItem
  root: string
  setRoot: (value: string) => void
  onClose: () => void
  snippet: (p: { title: string; text: string }) => ReactNode
}) {
  const items = useLibrary().data ?? []
  const base = root.replace(/[\\/]+$/, '')
  const path = `${base}/${item.root || '.'}`
  const name = item.name.replace(/[^\w.-]+/g, '-')
  const mistral = item.kind === 'mistral' ? ' \\\n  --tokenizer_mode mistral --config_format mistral --load_format mistral' : ''
  const precision = item.quant === 'FP16' || item.quant === 'FP8' ? `, variant="${item.quant.toLowerCase()}"` : ''
  return (
    <Dialog title={`Run ${item.name}`} onClose={onClose}>
      <div className="space-y-5">
        <Field label="Where your computer sees the models folder" hint="Saved in this browser.">
          <input className="field font-mono" value={root} onChange={(e) => setRoot(e.target.value)} />
        </Field>
        {item.format === 'file' ? (
          <>
            <Snippet title="ComfyUI" text={comfyPaths(base, items)} />
            <p className="text-muted text-sm">
              Add this to <code className="font-mono">extra_model_paths.yaml</code> in the ComfyUI folder and restart ComfyUI. It covers every single file in your library.
              {item.part
                ? <> This one shows up under <code className="font-mono">{item.part}</code>.</>
                : <> ModelVault could not tell what kind of file this is and put it under <code className="font-mono">checkpoints</code>. Move its line if that is wrong.</>}
            </p>
          </>
        ) : item.kind === 'pipeline' ? (
          <Snippet title="Diffusers (Python)" text={`from diffusers import DiffusionPipeline\n\npipe = DiffusionPipeline.from_pretrained(${JSON.stringify(path)}${precision})`} />
        ) : item.kind === 'adapter' ? (
          <Snippet title="vLLM" text={`vllm serve BASE_MODEL --enable-lora \\\n  --lora-modules ${name}=${quoted(path)}`} />
        ) : (
          <>
            <Snippet title="vLLM" text={`vllm serve ${quoted(path)} \\\n  --served-model-name ${name}${mistral}`} />
            <p className="text-muted text-sm">This works for the models vLLM supports. Transformers and SGLang can open the same folder.</p>
          </>
        )}
      </div>
    </Dialog>
  )
}

