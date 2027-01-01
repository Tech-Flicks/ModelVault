import { useQuery } from '@tanstack/react-query'
import { Power, RefreshCw } from 'lucide-react'
import { type FormEvent, type ReactNode, useState } from 'react'
import { api, queryClient } from '../api'
import { ago } from '../format'
import { Button, CopyButton, Dialog, Field, Problem, Section, Spinner, useAction } from '../ui'

type Name = 'llama-swap' | 'llama-cpp'
interface Server {
  root: string
  context: number
  command?: string
  url?: string
  file: string
  folder: string
  models: number | null
  left_out: { name: string; reason: string }[] | null
  changed_at: number | null
  error: string | null
  reload_error: string | null
}

const SERVERS: { name: Name; title: string; about: string }[] = [
  { name: 'llama-swap', title: 'llama-swap', about: 'Starts the model you ask for and stops the last one' },
  { name: 'llama-cpp', title: 'llama.cpp server', about: 'llama-server on its own, serving many models' },
]

const refresh = () =>
  Promise.all([queryClient.invalidateQueries({ queryKey: ['servers'] }), queryClient.invalidateQueries({ queryKey: ['library'] })])

export function Servers() {
  const { data, error, refetch } = useQuery({
    queryKey: ['servers'],
    queryFn: () => api<Partial<Record<Name, Server>>>('/servers'),
    refetchInterval: 30_000,
  })
  const [open, setOpen] = useState<Name | null>(null)
  const { busy, run } = useAction()
  if (error && !data) return <Problem error={error} retry={refetch} />
  if (!data) return <Spinner />
  const editing = SERVERS.find((s) => s.name === open)
  return (
    <Section title="Model servers" about="New downloads show up in llama-swap or llama.cpp by themselves, and deleted models disappear.">
      <ul className="panel divide-line divide-y">
        {SERVERS.map(({ name, title, about }) => {
          const s = data[name]
          return (
            <li key={name} className="flex flex-wrap items-center gap-x-2 gap-y-3 px-4 py-3 text-sm">
              <div className="min-w-0 grow basis-52">
                <h3 className="font-medium">{title}</h3>
                <p className="text-muted">{s ? <State server={s} /> : about}</p>
                {s?.error && <p className="text-bad mt-1">{s.error}</p>}
                {s?.reload_error && <p className="text-warn mt-1">{s.reload_error} Open Change to see how to connect it.</p>}
                {!!s?.left_out?.length && <LeftOut models={s.left_out} />}
              </div>
              <div className="flex items-center gap-2">
                {s && (
                  <Button look="quiet" aria-label={`Turn off ${title}`} title="Turn off" icon={<Power size={16} />} disabled={busy}
                    onClick={() => run(async () => { await api(`/servers/${name}`, 'DELETE'); await refresh() }, `Off. ${title} keeps the list it has now`)} />
                )}
                <Button onClick={() => setOpen(name)}>{s ? 'Change' : 'Set up'}</Button>
              </div>
            </li>
          )
        })}
      </ul>
      {(data['llama-swap'] || data['llama-cpp']) && (
        <div className="mt-4 flex flex-wrap items-center gap-3">
          <Button icon={<RefreshCw size={16} />} busy={busy} onClick={() => run(async () => { await api('/servers/sync', 'POST'); await refresh() }, 'The lists are up to date')}>Update now</Button>
          <p className="text-muted grow basis-60 text-xs">Only needed right after you copy in a model yourself. ModelVault looks for those every 5 minutes.</p>
        </div>
      )}
      {editing && <Setup server={editing} saved={data[editing.name]} onClose={() => setOpen(null)} />}
    </Section>
  )
}

const State = ({ server: s }: { server: Server }) =>
  s.models === null ? <>On</> : (
    <>On, with {s.models} {s.models === 1 ? 'model' : 'models'}{s.changed_at && `. The list last changed ${ago(s.changed_at)}`}.</>
  )

const LeftOut = ({ models }: { models: { name: string; reason: string }[] }) => (
  <details className="mt-1">
    <summary className="text-muted cursor-pointer">{models.length} left out</summary>
    <ul className="text-muted mt-1 space-y-1 text-xs">
      {models.map((m, i) => <li key={i}><span className="text-ink font-mono break-all">{m.name}</span>: {m.reason}</li>)}
    </ul>
  </details>
)

function Setup({ server, saved, onClose }: { server: (typeof SERVERS)[number]; saved?: Server; onClose: () => void }) {
  const swap = server.name === 'llama-swap'
  const program = swap ? 'llama-swap' : 'llama.cpp'
  const { busy, run } = useAction()
  const [problem, setProblem] = useState('')
  const [root, setRoot] = useState(saved?.root ?? '/models')
  const folder = `${root.trim().replace(/[\\/]+$/, '')}/modelvault-config`
  const save = (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault()
    const f = new FormData(e.currentTarget)
    setProblem('')
    // Problems are shown in here, because a toast would be behind the dialog.
    run(async () => {
      try {
        await api(`/servers/${server.name}`, 'PUT', {
          root, context: Number(f.get('context')), command: f.get('command') ?? '', url: f.get('url') ?? '',
        })
      } catch (x) {
        setProblem(x instanceof Error ? x.message : String(x))
        return
      }
      await refresh()
      onClose()
    })
  }
  return (
    <Dialog title={server.title} onClose={onClose}>
      <form onSubmit={save} className="space-y-4">
        <Field label={`Where ${program} sees the models folder`} hint="The path inside its container. It needs the same folder that ModelVault saves models to.">
          <input name="root" required value={root} onChange={(e) => setRoot(e.target.value)} autoComplete="off" spellCheck={false} className="field font-mono" />
        </Field>
        {swap && (
          <Field label="Command" hint="Starts llama.cpp. Add options for every model here, such as -ngl 99.">
            <input name="command" defaultValue={saved?.command ?? 'llama-server'} autoComplete="off" spellCheck={false} className="field font-mono" />
          </Field>
        )}
        <Field label="Context length, tokens" hint="Optional. Leave empty to let llama.cpp choose.">
          <input name="context" type="number" min={0} max={100_000_000} defaultValue={saved?.context || ''} className="field" />
        </Field>
        {!swap && (
          <Field label="Server address" hint="Lets ModelVault tell llama.cpp about new models. Without it, they appear after you restart llama.cpp.">
            <input name="url" defaultValue={saved?.url ?? ''} placeholder="http://192.168.1.10:8000" autoComplete="off" spellCheck={false} className="field font-mono" />
          </Field>
        )}
        <div className="border-line border-t pt-4">
          <h3 className="text-sm font-medium">Do this once in {program}</h3>
          <p className="text-muted mt-1 text-sm">
            {swap ? 'Save here first. Then add this to its arguments (Post Arguments on Unraid) and restart it. Your own config file keeps working next to it.'
              : 'Save here first. Then set this variable on its container and restart it. Remove any setting that loads one fixed model.'}
          </p>
          <Line text={swap ? `-config-dir ${quoted(folder)}` : `LLAMA_ARG_MODELS_PRESET=${folder}/llama-cpp.ini`} />
          <p className="text-muted mt-2 text-xs">
            {swap ? <>Needs llama-swap 230 or newer with <Code>-watch-config</Code> on. Its “unified” images use the variable <Code>LLAMA_SWAP_CONFIG_DIR</Code> instead. When the list changes, llama-swap restarts and unloads the running model.</>
              : <>Without Docker, start it with <Code>--models-preset</Code> and the same path. Models that are already running carry on when the list changes.</>}
          </p>
        </div>
        {problem && <p role="alert" className="text-bad text-sm">{problem}</p>}
        <Button type="submit" look="primary" busy={busy}>{saved ? 'Save' : 'Save and turn on'}</Button>
      </form>
    </Dialog>
  )
}

const quoted = (path: string) => (/\s/.test(path) ? `"${path}"` : path)
const Code = ({ children }: { children: ReactNode }) => <code className="font-mono">{children}</code>
const Line = ({ text }: { text: string }) => (
  <div className="bg-sunken mt-2 flex items-center gap-2 rounded-md py-1 pr-1 pl-3">
    <code className="min-w-0 grow font-mono text-xs break-all">{text}</code>
    <CopyButton text={text} look="quiet" />
  </div>
)
