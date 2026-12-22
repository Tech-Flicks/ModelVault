import { useQuery } from '@tanstack/react-query'
import { Send, Trash2 } from 'lucide-react'
import { type FormEvent, type ReactNode, useState } from 'react'
import { api, queryClient } from '../api'
import { ago } from '../format'
import { Button, Dialog, Field, Problem, Section, Spinner, useAction } from '../ui'

type Name = 'discord' | 'ntfy' | 'unraid'
interface Failure { at: number; message: string }
interface Channel { url: string | null; hint: string | null; insecure: boolean; error: Failure | null }
interface Config {
  channels: Partial<Record<Name, Channel>>
  events: { finished: boolean; failed: boolean; updates: boolean }
  check: { every: 'day' | 'week' | 'never'; checked_at: number | null; error: Failure | null }
}

const CHANNELS: { name: Name; title: string; about: string; url: string; example: string; secret?: string; help: ReactNode }[] = [
  {
    name: 'discord',
    title: 'Discord',
    about: 'A message in a channel of your server',
    url: 'Webhook address',
    example: 'https://discord.com/api/webhooks/…',
    help: 'In Discord, open the channel’s settings, then Integrations > Webhooks > New Webhook, and copy its URL.',
  },
  {
    name: 'ntfy',
    title: 'ntfy',
    about: 'A push message on your phone or computer',
    url: 'Topic address',
    example: 'https://ntfy.sh/my-secret-topic',
    secret: 'Access token',
    help: 'Subscribe to the same topic in the ntfy app. On ntfy.sh, anyone who knows a topic’s name can read it, so choose one that is hard to guess. Only a protected topic needs a token.',
  },
  {
    name: 'unraid',
    title: 'Unraid',
    about: 'A notification on your Unraid server, and wherever it forwards them',
    url: 'Server address',
    example: 'http://192.168.1.10',
    secret: 'API key',
    help: 'Needs Unraid 7.2 or newer. In Unraid, open Settings > Management Access > API Keys and create a key that may create Notifications. It needs no other permission.',
  },
]

const refresh = () => queryClient.invalidateQueries({ queryKey: ['alerts'] })

export function Alerts() {
  const { data, error, refetch } = useQuery({ queryKey: ['alerts'], queryFn: () => api<Config>('/alerts') })
  const [open, setOpen] = useState<Name | null>(null)
  const { busy, run } = useAction()
  if (error && !data) return <Problem error={error} retry={refetch} />
  if (!data) return <Spinner />
  const editing = CHANNELS.find((c) => c.name === open)
  return (
    <Section title="Alerts" about="Get a message when a download ends or a model you own has a newer version.">
      <ul className="panel divide-line divide-y">
        {CHANNELS.map(({ name, title, about }) => {
          const c = data.channels[name]
          return (
            <li key={name} className="flex flex-wrap items-center gap-x-2 gap-y-3 px-4 py-3 text-sm">
              <div className="min-w-0 grow basis-52">
                <h3 className="font-medium">{title}</h3>
                <p className="text-muted break-words">
                  {c ? <>On, using {c.url ?? 'the webhook'}{c.hint && <>{c.url ? ' with the ' + (name === 'ntfy' ? 'token' : 'key') : ''} ending in <code className="font-mono">{c.hint}</code></>}</> : about}
                </p>
                {c?.error && <p className="text-bad mt-1">The last alert {ago(c.error.at)} was not delivered. {c.error.message}</p>}
              </div>
              <div className="flex items-center gap-2">
              {c && (
                <>
                  <Button look="quiet" aria-label={`Send a test to ${title}`} title="Send a test" icon={<Send size={16} />} disabled={busy}
                    onClick={() => run(async () => { await api(`/alerts/${name}/test`, 'POST'); await refresh() }, `Test sent to ${title}`)} />
                  <Button look="quiet" aria-label={`Remove ${title}`} title="Remove" icon={<Trash2 size={16} />} disabled={busy}
                    onClick={() => run(async () => { await api(`/alerts/${name}`, 'DELETE'); await refresh() }, `${title} alerts are off`)} />
                </>
              )}
              <Button onClick={() => setOpen(name)}>{c ? 'Change' : 'Set up'}</Button>
              </div>
            </li>
          )
        })}
      </ul>
      <When config={data} />
      {editing && <Setup channel={editing} saved={data.channels[editing.name]} onClose={() => setOpen(null)} />}
    </Section>
  )
}

function When({ config }: { config: Config }) {
  const { busy, run } = useAction()
  const [every, setEvery] = useState(config.check.every)
  const save = (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault()
    const f = new FormData(e.currentTarget)
    run(async () => {
      await api('/alerts', 'PUT', {
        finished: f.has('finished'),
        failed: f.has('failed'),
        // A box that is greyed out keeps its choice.
        ...(every !== 'never' && { updates: f.has('updates') }),
        check_every: every,
      })
      await refresh()
    }, 'Saved')
  }
  const box = (name: keyof Config['events'], label: string, disabled = false) => (
    <label className={disabled ? 'flex items-center gap-2.5 text-sm opacity-50' : 'flex items-center gap-2.5 text-sm'}>
      <input type="checkbox" name={name} defaultChecked={config.events[name]} disabled={disabled} className="accent-accent size-4" /> {label}
    </label>
  )
  const { checked_at, error } = config.check
  return (
    <form onSubmit={save} className="mt-6 space-y-5">
      <fieldset className="space-y-2.5">
        <legend className="mb-2.5 text-sm font-medium">Send an alert when</legend>
        {box('finished', 'A download finishes')}
        {box('failed', 'A download fails')}
        {box('updates', 'A model in the library has a newer version', every === 'never')}
      </fieldset>
      <div className="max-w-64">
        <Field label="Look for newer versions" hint={checked_at ? `Last checked ${ago(checked_at)}.` : undefined}>
          <select value={every} onChange={(e) => setEvery(e.target.value as typeof every)} className="field">
            <option value="day">Every day</option>
            <option value="week">Every week</option>
            <option value="never">Only when I ask in the library</option>
          </select>
        </Field>
      </div>
      {error && <p className="text-warn text-sm">The last check had a problem. {error.message}</p>}
      <Button type="submit" busy={busy}>Save</Button>
    </form>
  )
}

function Setup({ channel: c, saved, onClose }: { channel: (typeof CHANNELS)[number]; saved?: Channel; onClose: () => void }) {
  const { busy, run } = useAction()
  const [problem, setProblem] = useState('')
  const save = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault()
    const f = new FormData(e.currentTarget)
    setProblem('')
    // Problems are shown in here, because a toast would be behind the dialog.
    const ok = await run(async () => {
      try {
        await api(`/alerts/${c.name}`, 'PUT', { url: f.get('url'), secret: f.get('secret') ?? '', insecure: f.has('insecure') })
      } catch (x) {
        setProblem(x instanceof Error ? x.message : String(x))
        return
      }
      await refresh()
      onClose()
    })
    return ok
  }
  return (
    <Dialog title={`${c.title} alerts`} onClose={onClose}>
      <form onSubmit={save} className="space-y-4">
        <p className="text-muted text-sm">{c.help}</p>
        <Field label={c.url}>
          <input name="url" required autoComplete="off" spellCheck={false} defaultValue={saved?.url ?? ''} placeholder={c.example} className="field font-mono" />
        </Field>
        {c.secret && (
          <Field label={c.secret} hint={saved?.hint ? 'Leave empty to keep the saved one.' : c.name === 'ntfy' ? 'Optional.' : undefined}>
            <input name="secret" type="password" autoComplete="off" required={c.name === 'unraid' && !saved} placeholder={saved?.hint ?? ''} className="field font-mono" />
          </Field>
        )}
        {c.name === 'unraid' && (
          <label className="flex items-start gap-2.5 text-sm">
            <input type="checkbox" name="insecure" defaultChecked={saved?.insecure} className="accent-accent mt-0.5 size-4" />
            <span>Accept a self-signed certificate<span className="text-muted block text-xs">For an https:// address with Unraid’s own certificate.</span></span>
          </label>
        )}
        {problem && <p role="alert" className="text-bad text-sm">{problem}</p>}
        <Button type="submit" look="primary" busy={busy} icon={<Send size={16} />}>Send a test and save</Button>
      </form>
    </Dialog>
  )
}
