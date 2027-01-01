import { useQuery } from '@tanstack/react-query'
import { LogOut, Trash2 } from 'lucide-react'
import { type FormEvent, useState } from 'react'
import { signOut } from '../App'
import { api, queryClient, useAuth, type User, useScores, useUser } from '../api'
import { IDEA, problem } from '../feedback'
import { ago } from '../format'
import { applyTheme, savedTheme, type Theme } from '../theme'
import { Button, Dialog, Field, PageTitle, Problem, Section, Spinner, useAction } from '../ui'
import { Alerts } from './Alerts'
import { ApiKeys } from './ApiKeys'
import { Servers } from './Servers'

interface Config {
  engine: 'auto' | 'http'
  max_active: number
  connections: number
  speed_limit_mbps: number
  hf_token_source: 'settings' | 'environment' | null
  hf_token_hint: string | null
  aa_api_key_source: 'settings' | 'environment' | null
  aa_api_key_hint: string | null
}

export function Settings() {
  const user = useUser()
  const version = useAuth().data?.version
  return (
    <>
      <PageTitle title="Settings" />
      <Machine user={user} />
      {user.role === 'admin' && <Server />}
      {user.role === 'admin' && <Servers />}
      {user.role === 'admin' && <Alerts />}
      {user.role === 'admin' && <People me={user} />}
      <ApiKeys />
      <Account />
      <p className="text-muted flex flex-wrap gap-x-4 gap-y-2 text-xs">
        <span>ModelVault {version}</span>
        <a href={problem(version)} target="_blank" rel="noreferrer" className="hover:text-ink underline">Report a problem</a>
        <a href={IDEA} target="_blank" rel="noreferrer" className="hover:text-ink underline">Suggest an idea</a>
      </p>
    </>
  )
}

function Machine({ user }: { user: User }) {
  const { busy, run } = useAction()
  const save = (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault()
    const f = new FormData(e.currentTarget)
    run(async () => {
      await api('/auth/prefs', 'PUT', { vram_gb: Number(f.get('vram')), ram_gb: Number(f.get('ram')) })
      await queryClient.invalidateQueries({ queryKey: ['auth'] })
    }, 'Saved')
  }
  return (
    <Section title="Your machine" about="The computer you run models on. The Model Hub uses this to show which quants fit.">
      <form onSubmit={save} className="flex flex-wrap items-end gap-4">
        <div className="w-36"><Field label="GPU memory, GB"><input name="vram" type="number" min={0} max={4096} step="any" defaultValue={user.prefs.vram_gb || ''} placeholder="0" className="field" /></Field></div>
        <div className="w-36"><Field label="System RAM, GB"><input name="ram" type="number" min={0} max={16384} step="any" defaultValue={user.prefs.ram_gb || ''} placeholder="0" className="field" /></Field></div>
        <Button type="submit" busy={busy} className="h-10">Save</Button>
      </form>
      <p className="text-muted mt-3 text-xs">On a Mac with unified memory, enter about 75% of it as GPU memory and leave RAM empty.</p>
    </Section>
  )
}

function Server() {
  const { data, error, refetch } = useQuery({ queryKey: ['settings'], queryFn: () => api<Config>('/settings') })
  if (error) return <Problem error={error} retry={refetch} />
  if (!data) return <Spinner />
  return (
    <>
      <Token config={data} />
      <ScoresKey config={data} />
      <Speed config={data} />
    </>
  )
}

function Token({ config }: { config: Config }) {
  const { busy, run } = useAction()
  const [value, setValue] = useState('')
  const save = (hf_token: string, done: string) =>
    run(async () => {
      await api('/settings', 'PUT', { hf_token })
      setValue('')
      await queryClient.invalidateQueries()
    }, done)
  return (
    <Section title="Hugging Face token" about="Raises rate limits and unlocks gated models. A token with read access is enough.">
      {config.hf_token_source && (
        <p className="mb-4 flex flex-wrap items-center gap-3 text-sm">
          <span>
            Using the token ending in <code className="font-mono">{config.hf_token_hint}</code>
            {config.hf_token_source === 'environment' && ', from the HF_TOKEN variable'}.
          </span>
          {config.hf_token_source === 'settings' && <Button look="danger" busy={busy} onClick={() => save('', 'Token removed')}>Remove</Button>}
        </p>
      )}
      <form className="flex items-end gap-3" onSubmit={(e) => { e.preventDefault(); save(value.trim(), 'Token works and is saved') }}>
        <div className="grow">
          <Field label={config.hf_token_source ? 'Replace token' : 'Token'}>
            <input type="password" autoComplete="off" value={value} onChange={(e) => setValue(e.target.value)} placeholder="hf_…" className="field font-mono" />
          </Field>
        </div>
        <Button type="submit" className="h-10" busy={busy} disabled={!value.trim()}>Test and save</Button>
      </form>
      <a className="text-accent mt-3 inline-block text-sm underline" href="https://huggingface.co/settings/tokens" target="_blank" rel="noreferrer">Create a token on Hugging Face</a>
    </Section>
  )
}

function ScoresKey({ config }: { config: Config }) {
  const { busy, run } = useAction()
  const [value, setValue] = useState('')
  const scores = useScores().data
  const save = (aa_api_key: string, done: string) =>
    run(async () => {
      await api('/settings', 'PUT', { aa_api_key })
      setValue('')
      await queryClient.invalidateQueries()
    }, done)
  return (
    <Section title="Intelligence scores" about="Optional. Shows Artificial Analysis scores and ranks in the Model Hub. Without a key, the Model Hub works as usual.">
      {config.aa_api_key_source && (
        <>
          <p className="mb-4 flex flex-wrap items-center gap-3 text-sm">
            <span>
              Using the key ending in <code className="font-mono">{config.aa_api_key_hint}</code>
              {config.aa_api_key_source === 'environment' && ', from the AA_API_KEY variable'}.
              {scores?.updated_at && ` ${scores.models} ranked models, updated ${ago(scores.updated_at)}.`}
            </span>
            {config.aa_api_key_source === 'settings' && <Button look="danger" busy={busy} onClick={() => save('', 'Key removed')}>Remove</Button>}
          </p>
          {scores?.error && <p className="text-warn mb-4 text-sm">The last update failed. {scores.error}</p>}
        </>
      )}
      <form className="flex items-end gap-3" onSubmit={(e) => { e.preventDefault(); save(value.trim(), 'Key works and is saved') }}>
        <div className="grow">
          <Field label={config.aa_api_key_source ? 'Replace key' : 'API key'}>
            <input type="password" autoComplete="off" value={value} onChange={(e) => setValue(e.target.value)} className="field font-mono" />
          </Field>
        </div>
        <Button type="submit" className="h-10" busy={busy} disabled={!value.trim()}>Test and save</Button>
      </form>
      <p className="text-muted mt-3 text-xs">
        The free plan is enough: the list is fetched once a day. It is for internal use only, so scores never appear on share pages.
      </p>
      <a className="text-accent mt-2 inline-block text-sm underline" href="https://artificialanalysis.ai/data-api" target="_blank" rel="noreferrer">Get a free key from Artificial Analysis</a>
    </Section>
  )
}

function Speed({ config }: { config: Config }) {
  const { busy, run } = useAction()
  const save = (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault()
    const f = new FormData(e.currentTarget)
    run(async () => {
      await api('/settings', 'PUT', {
        engine: f.get('engine'),
        max_active: Number(f.get('max_active')),
        connections: Number(f.get('connections')),
        speed_limit_mbps: Number(f.get('limit')),
      })
      await queryClient.invalidateQueries({ queryKey: ['settings'] })
    }, 'Saved')
  }
  return (
    <Section title="Download speed" about="Changes apply to downloads that start or resume from now on. The speed limit applies right away.">
      <form onSubmit={save} className="space-y-4">
        <Field label="Method" hint="Xet is Hugging Face's own transfer protocol. If it does not work on your network, ModelVault switches to plain HTTPS by itself.">
          <select name="engine" defaultValue={config.engine} className="field">
            <option value="auto">Xet when available (recommended)</option>
            <option value="http">Plain HTTPS only, uses less memory and CPU</option>
          </select>
        </Field>
        <div className="grid gap-4 sm:grid-cols-3">
          <Field label="Models at once"><input name="max_active" type="number" min={1} max={8} required defaultValue={config.max_active} className="field" /></Field>
          <Field label="HTTPS connections"><input name="connections" type="number" min={1} max={32} required defaultValue={config.connections} className="field" /></Field>
          <Field label="Limit, MB per second" hint="0 means no limit."><input name="limit" type="number" min={0} step="any" required defaultValue={config.speed_limit_mbps} className="field" /></Field>
        </div>
        <Button type="submit" busy={busy}>Save</Button>
      </form>
    </Section>
  )
}

function People({ me }: { me: User }) {
  const { data } = useQuery({ queryKey: ['users'], queryFn: () => api<User[]>('/users') })
  const { busy, run } = useAction()
  const [doomed, setDoomed] = useState<User | null>(null)
  const refresh = () => queryClient.invalidateQueries({ queryKey: ['users'] })
  const add = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault()
    const form = e.currentTarget
    const body = Object.fromEntries(new FormData(form))
    if (await run(async () => { await api('/users', 'POST', body); await refresh() }, `${body.username} can sign in now`)) form.reset()
  }
  return (
    <Section title="People" about="Members can browse, download and share. Only admins can delete models and change server settings.">
      <ul className="panel divide-line mb-5 divide-y">
        {data?.map((u) => (
          <li key={u.id} className="flex h-13 items-center gap-3 px-4 text-sm">
            <span className="grow truncate font-medium">{u.username}{u.id === me.id && <span className="text-muted font-normal"> (you)</span>}</span>
            <span className="text-muted">{u.role === 'admin' ? 'Admin' : 'Member'}, since {ago(u.created_at)}</span>
            {u.id !== me.id && <Button look="quiet" aria-label={`Delete ${u.username}`} icon={<Trash2 size={16} />} onClick={() => setDoomed(u)} />}
          </li>
        ))}
      </ul>
      <form onSubmit={add} className="grid items-end gap-3 sm:grid-cols-[1fr_1fr_7rem_auto]">
        <Field label="Username"><input name="username" required maxLength={64} autoComplete="off" className="field" /></Field>
        <Field label="Password"><input name="password" type="password" required minLength={8} autoComplete="new-password" className="field" /></Field>
        <Field label="Role"><select name="role" className="field"><option value="member">Member</option><option value="admin">Admin</option></select></Field>
        <Button type="submit" busy={busy} className="h-10">Add</Button>
      </form>
      {doomed && (
        <Dialog title={`Delete ${doomed.username}?`} onClose={() => setDoomed(null)}>
          <p className="text-sm">They are signed out and every link they shared stops working. Models they downloaded stay.</p>
          <div className="mt-5 flex justify-end gap-2">
            <Button onClick={() => setDoomed(null)}>Keep</Button>
            <Button look="danger" busy={busy} onClick={async () => { if (await run(async () => { await api(`/users/${doomed.id}`, 'DELETE'); await refresh() }, 'Account deleted')) setDoomed(null) }}>Delete account</Button>
          </div>
        </Dialog>
      )}
    </Section>
  )
}

function Account() {
  const { busy, run } = useAction()
  const [theme, setTheme] = useState<Theme>(savedTheme())
  const change = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault()
    const form = e.currentTarget
    if (await run(() => api('/auth/password', 'POST', Object.fromEntries(new FormData(form))), 'Password changed. Other devices were signed out.')) form.reset()
  }
  return (
    <Section title="Your account">
      <form onSubmit={change} className="grid items-end gap-3 sm:grid-cols-[1fr_1fr_auto]">
        <Field label="Current password"><input name="current" type="password" required autoComplete="current-password" className="field" /></Field>
        <Field label="New password"><input name="new" type="password" required minLength={8} autoComplete="new-password" className="field" /></Field>
        <Button type="submit" busy={busy} className="h-10">Change</Button>
      </form>
      <div className="mt-6 flex items-end gap-3">
        <div className="w-40">
          <Field label="Theme">
            <select className="field" value={theme} onChange={(e) => { const t = e.target.value as Theme; setTheme(t); applyTheme(t) }}>
              <option value="system">Match device</option><option value="light">Light</option><option value="dark">Dark</option>
            </select>
          </Field>
        </div>
        <Button className="h-10" icon={<LogOut size={16} />} onClick={signOut}>Sign out</Button>
      </div>
    </Section>
  )
}
