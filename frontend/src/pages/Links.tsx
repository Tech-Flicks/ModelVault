import { useQuery } from '@tanstack/react-query'
import { KeyRound, Trash2 } from 'lucide-react'
import { Link } from 'react-router'
import { api, queryClient, type Share, useUser } from '../api'
import { ago, bytes } from '../format'
import { Button, CopyButton, Empty, Logo, PageTitle, Problem, Spinner, useAction } from '../ui'

export const shareUrl = (s: Share) => s.url ?? `${location.origin}/s/${s.token}`

export function Links() {
  const { data, error, refetch } = useQuery({ queryKey: ['shares'], queryFn: () => api<Share[]>('/shares') })
  const me = useUser()
  const { run } = useAction()
  const remove = (s: Share) =>
    run(async () => {
      await api(`/shares/${s.id}`, 'DELETE')
      await queryClient.invalidateQueries({ queryKey: ['shares'] })
    }, 'Link removed')
  if (error) return <Problem error={error} retry={refetch} />
  if (!data) return <Spinner />
  return (
    <>
      <PageTitle title="Download links" />
      {!data.length ? (
        <Empty title="No links yet">
          Open a model in your <Link to="/library" className="text-accent underline">library</Link> and choose Share. Whoever gets the link can download it without an account.
        </Empty>
      ) : (
        <ul className="panel divide-line divide-y">
          {data.map((s) => (
            <li key={s.id} className="flex flex-wrap items-center gap-x-4 gap-y-2 p-4">
              <Logo org={s.logo_org} size={36} />
              <div className="min-w-0 grow basis-52">
                <p className="truncate font-medium">{s.title}</p>
                <p className="text-muted flex flex-wrap items-center gap-x-1.5 text-sm">
                  {s.files} {s.files === 1 ? 'file' : 'files'}, {bytes(s.size)} · {s.downloads} {s.downloads === 1 ? 'download' : 'downloads'} ·{' '}
                  {s.expired ? <span className="text-bad">expired</span> : s.expires_at ? `expires ${ago(s.expires_at)}` : 'never expires'}
                  {s.protected && <span className="inline-flex items-center gap-1">· <KeyRound size={13} /> password</span>}
                  {s.username !== me.username && ` · by ${s.username}`}
                </p>
              </div>
              {!s.expired && <CopyButton text={shareUrl(s)}>Copy link</CopyButton>}
              <Button look="quiet" aria-label={`Remove link to ${s.title}`} title="Remove link" icon={<Trash2 size={17} />} onClick={() => remove(s)} />
            </li>
          ))}
        </ul>
      )}
    </>
  )
}
