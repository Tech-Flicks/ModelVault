import { useQuery } from '@tanstack/react-query'
import { Trash2 } from 'lucide-react'
import { type FormEvent, useState } from 'react'
import { api, queryClient, useUser } from '../api'
import { ago } from '../format'
import { Button, CopyButton, Dialog, Field, Problem, Section, useAction } from '../ui'

interface ApiKey {
  id: number
  name: string
  /** The last characters, to tell keys apart. */
  hint: string
  can_download: boolean
  created_at: number
  expires_at: number | null
  expired: boolean
  last_used_at: number | null
  username: string
}

const GUIDE = 'https://github.com/Tech-Flicks/ModelVault#api-keys'
const refresh = () => queryClient.invalidateQueries({ queryKey: ['keys'] })

export function ApiKeys() {
  const me = useUser()
  const { data, error, refetch } = useQuery({ queryKey: ['keys'], queryFn: () => api<ApiKey[]>('/keys') })
  const { busy, run } = useAction()
  const [made, setMade] = useState<{ name: string; key: string } | null>(null)
  const [doomed, setDoomed] = useState<ApiKey | null>(null)

  const add = (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault()
    const form = e.currentTarget
    const f = new FormData(form)
    run(async () => {
      const body = { name: String(f.get('name')), can_download: f.get('access') === 'download', days: Number(f.get('days')) || null }
      const { key } = await api<{ key: string }>('/keys', 'POST', body)
      setMade({ name: body.name.trim(), key })
      form.reset()
      await refresh()
    })
  }
  const remove = (k: ApiKey) =>
    run(async () => {
      await api(`/keys/${k.id}`, 'DELETE')
      await refresh()
      setDoomed(null)
    }, 'Key deleted')

  return (
    <Section title="API keys" about="Let scripts and AI agents search for models and queue downloads. A key can never delete models or change settings.">
      {error && !data && <div className="mb-5"><Problem error={error} retry={refetch} /></div>}
      {!!data?.length && (
        <ul className="panel divide-line mb-5 divide-y">
          {data.map((k) => (
            <li key={k.id} className="flex items-center gap-3 px-4 py-3 text-sm">
              <div className="min-w-0 grow">
                <p className="truncate">
                  <span className="font-medium">{k.name}</span> <code className="text-muted font-mono">…{k.hint}</code>
                  {k.username !== me.username && <span className="text-muted"> by {k.username}</span>}
                </p>
                <p className="text-muted">
                  {k.can_download ? 'Search and download' : 'Search only'} · {k.last_used_at ? `used ${ago(k.last_used_at)}` : 'never used'}
                  {k.expired ? <> · <span className="text-bad">expired</span></> : k.expires_at && ` · expires ${ago(k.expires_at)}`}
                </p>
              </div>
              <Button look="quiet" aria-label={`Delete ${k.name}`} title="Delete" icon={<Trash2 size={16} />} onClick={() => setDoomed(k)} />
            </li>
          ))}
        </ul>
      )}
      <form onSubmit={add} className="grid items-end gap-3 sm:grid-cols-[1fr_12rem_7rem_auto]">
        <Field label="Name"><input name="name" required maxLength={64} autoComplete="off" placeholder="Nightly script" className="field" /></Field>
        <Field label="Access">
          <select name="access" className="field"><option value="download">Search and download</option><option value="search">Search only</option></select>
        </Field>
        <Field label="Expires">
          <select name="days" className="field"><option value="">Never</option><option value="30">30 days</option><option value="90">90 days</option><option value="365">1 year</option></select>
        </Field>
        <Button type="submit" busy={busy} className="h-10">Create</Button>
      </form>
      <a className="text-accent mt-3 inline-block text-sm underline" href={GUIDE} target="_blank" rel="noreferrer">How to use a key</a>

      {made && (
        <Dialog title={`Key for ${made.name}`} onClose={() => setMade(null)}>
          <p className="text-sm">Copy it now. ModelVault does not show it again.</p>
          <Copyable text={made.key} />
          <p className="mt-5 text-sm">Try it in a terminal:</p>
          <Copyable text={`curl -H "Authorization: Bearer ${made.key}" "${location.origin}/api/hub/search?q=qwen"`} />
          <p className="mt-5 text-sm">An AI agent can read what it may do here, with the same key:</p>
          <Copyable text={`${location.origin}/api/openapi.json`} />
        </Dialog>
      )}
      {doomed && (
        <Dialog title={`Delete ${doomed.name}?`} onClose={() => setDoomed(null)}>
          <p className="text-sm">Whatever uses this key loses access right away. Downloads it queued carry on.</p>
          <div className="mt-5 flex justify-end gap-2">
            <Button onClick={() => setDoomed(null)}>Keep</Button>
            <Button look="danger" busy={busy} onClick={() => remove(doomed)}>Delete key</Button>
          </div>
        </Dialog>
      )}
    </Section>
  )
}

const Copyable = ({ text }: { text: string }) => (
  <div className="mt-2 flex items-start gap-2">
    <code className="bg-sunken min-w-0 grow rounded-md px-3 py-2 font-mono text-xs leading-5 break-all">{text}</code>
    <CopyButton text={text} />
  </div>
)
