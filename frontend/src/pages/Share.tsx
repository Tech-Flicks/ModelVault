import { useQuery } from '@tanstack/react-query'
import { ArrowDownToLine } from 'lucide-react'
import { type FormEvent, useState } from 'react'
import { useParams } from 'react-router'
import { api } from '../api'
import { Brand } from '../App'
import { ago, bytes, quoted } from '../format'
import { Button, CopyButton, Field, Logo, Problem, Spinner } from '../ui'

interface PublicShare {
  title: string
  has_logo: boolean
  locked: boolean
  protected?: boolean
  expires_at: number | null
  files?: { name: string; path: string; size: number }[]
}

export function SharePage() {
  const { token } = useParams()
  const { data, error, refetch } = useQuery({
    queryKey: ['public', token],
    queryFn: () => api<PublicShare>(`/public/shares/${token}`),
    staleTime: Infinity,
  })
  return (
    <main className="mx-auto max-w-2xl px-5 py-10 sm:py-16">
      <Brand />
      <div className="mt-8">
        {error ? <Problem error={error} /> : !data ? <Spinner /> : (
          <>
            <header className="mb-6 flex items-center gap-4">
              <Logo org={data.title} src={data.has_logo ? `/api/public/shares/${token}/logo` : undefined} size={56} />
              <div className="min-w-0">
                <h1 className="text-xl font-semibold tracking-tight break-words sm:text-2xl">{data.title}</h1>
                {data.expires_at && <p className="text-muted text-sm">This link expires {ago(data.expires_at)}.</p>}
              </div>
            </header>
            {data.locked ? <Unlock token={token!} done={refetch} /> : <Files share={data} token={token!} />}
          </>
        )}
      </div>
    </main>
  )
}

function Unlock({ token, done }: { token: string; done: () => unknown }) {
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  async function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault()
    const password = new FormData(e.currentTarget).get('password')
    setBusy(true)
    try {
      await api(`/public/shares/${token}/unlock`, 'POST', { password })
      await done()
    } catch (e) {
      setError((e as Error).message)
    }
    setBusy(false)
  }
  return (
    <form onSubmit={submit} className="panel space-y-4 p-5">
      <Field label="Password" hint="Whoever sent you this link has it.">
        <input name="password" type="password" className="field" required autoFocus />
      </Field>
      {error && <p role="alert" className="text-bad text-sm">{error}</p>}
      <Button type="submit" look="primary" busy={busy}>Open</Button>
    </form>
  )
}

function Files({ share, token }: { share: PublicShare; token: string }) {
  const files = share.files ?? []
  const url = (path: string) => `/s/${token}/${path.split('/').map(encodeURIComponent).join('/')}`
  const auth = share.protected ? '-u :PASSWORD ' : ''
  const script = files.map((f) => `curl -L -C - ${auth}${f.name.includes('/') ? `--create-dirs -o ${quoted(f.name)}` : '-O'} "${location.origin}${url(f.path)}"`).join('\n')
  if (!files.length) return <Problem error="These files are no longer on the server. Ask the person who sent you the link." />
  return (
    <>
      <ul className="panel divide-line divide-y">
        {files.map((f) => (
          <li key={f.path} className="flex items-center gap-4 p-4">
            <div className="min-w-0 grow">
              <p className="font-mono text-sm break-all">{f.name}</p>
              <p className="text-muted mt-0.5 text-sm">{bytes(f.size)}</p>
            </div>
            <a href={url(f.path)} download className="bg-accent text-on-accent inline-flex h-9 shrink-0 items-center gap-2 rounded-md px-3.5 text-sm font-medium hover:opacity-90">
              <ArrowDownToLine size={16} /> Download
            </a>
          </li>
        ))}
      </ul>
      {files.length > 1 && <p className="text-muted mt-3 text-sm">You need all {files.length} files. {files.some((f) => f.name.includes('/')) ? 'Keep them in the folders shown here. The terminal commands below do that for you.' : 'Keep them in the same folder.'}</p>}
      <details className="mt-6 text-sm">
        <summary className="font-medium">Download from a terminal</summary>
        <pre className="bg-sunken mt-3 mb-2 overflow-x-auto rounded-md p-3 font-mono text-xs leading-relaxed">{script}</pre>
        <CopyButton text={script}>Copy commands</CopyButton>
        <p className="text-muted mt-2">Run them again after an interruption and they continue where they stopped.</p>
      </details>
    </>
  )
}
