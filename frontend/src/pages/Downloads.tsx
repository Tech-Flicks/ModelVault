import { Pause, Play, RotateCw, Trash2, X } from 'lucide-react'
import { Link } from 'react-router'
import { api, isActive, type Job, queryClient, useDownloads } from '../api'
import { ago, bytes, duration } from '../format'
import { Button, Empty, Logo, Meter, PageTitle, Problem, Spinner, useAction } from '../ui'

const WORDS: Record<Job['status'], string> = {
  queued: 'Waiting for its turn',
  downloading: 'Downloading',
  verifying: 'Checking the file',
  paused: 'Paused',
  completed: 'Saved',
  failed: 'Failed',
  cancelled: 'Cancelled',
}

export function Downloads() {
  const { data: jobs, error, refetch } = useDownloads()
  const { run } = useAction()
  const act = (path: string, method = 'POST') =>
    run(async () => {
      await api(`/downloads${path}`, method)
      await queryClient.invalidateQueries({ queryKey: ['downloads'] })
    })
  if (error && !jobs) return <Problem error={error} retry={refetch} />
  if (!jobs) return <Spinner />

  const open = jobs.filter((j) => isActive(j) || j.status === 'paused' || j.status === 'failed')
  const closed = jobs.filter((j) => j.status === 'completed' || j.status === 'cancelled')
  const speed = open.reduce((n, j) => n + j.speed, 0)

  return (
    <>
      <PageTitle title="Downloads">{speed > 0 && <span className="font-mono text-sm">{bytes(speed)}/s</span>}</PageTitle>
      {!jobs.length && (
        <Empty title="Nothing downloading">
          Find a model in the <Link to="/" className="text-accent underline">store</Link>, pick a quant, and it shows up here.
        </Empty>
      )}
      <ul className="space-y-3">{open.map((j) => <Row key={j.id} job={j} act={act} />)}</ul>
      {closed.length > 0 && (
        <section className={open.length ? 'mt-10' : ''}>
          <div className="mb-3 flex items-center">
            <h2 className="grow font-semibold">Finished</h2>
            <Button look="quiet" onClick={() => act('/clear')}>Clear list</Button>
          </div>
          <ul className="panel divide-line divide-y">
            {closed.map((j) => (
              <li key={j.id} className="flex items-center gap-3 px-4 py-3 text-sm">
                <Logo org={j.logo_org} size={28} />
                <div className="min-w-0 grow">
                  <Link to={`/m/${j.repo}`} className="block truncate font-medium hover:underline">{j.repo.split('/')[1]}</Link>
                  <span className="text-muted font-mono text-xs">{j.label}</span>
                </div>
                <span className="text-muted hidden sm:inline">{bytes(j.total_bytes)}</span>
                <span className="text-muted w-36 text-right">{WORDS[j.status]} {j.finished_at && ago(j.finished_at)}</span>
              </li>
            ))}
          </ul>
        </section>
      )}
    </>
  )
}

function checkProgress(j: Job) {
  const index = j.files.findIndex((f) => f.path === j.file)
  const checked = j.checked_bytes ?? 0
  if (index < 0) return 'Comparing with the checksum from Hugging Face'
  const { size } = j.files[index]
  const which = j.files.length > 1 ? `File ${index + 1} of ${j.files.length}` : ''
  const progress =
    checked < size
      ? `${bytes(checked)} of ${bytes(size)} compared with the checksum from Hugging Face`
      : 'Waiting for the disk to finish saving'
  return [which, progress].filter(Boolean).join(' · ')
}

function Row({ job: j, act }: { job: Job; act: (path: string, method?: string) => void }) {
  const checking = j.status === 'verifying'
  const left = j.speed > 0 ? duration((j.total_bytes - j.done_bytes) / j.speed) : ''
  const details = checking
    ? checkProgress(j)
    : [
        `${bytes(j.done_bytes)} of ${bytes(j.total_bytes)}`,
        j.status === 'downloading' && j.speed > 0 && `${bytes(j.speed)}/s`,
        j.status === 'downloading' && left && `${left} left`,
        j.status === 'downloading' && j.engine === 'xet' && 'Xet',
      ].filter(Boolean).join(' · ')
  return (
    <li className="panel p-4">
      <div className="flex items-center gap-4">
        <Logo org={j.logo_org} size={40} />
        <div className="min-w-0 grow">
          <Link to={`/m/${j.repo}`} className="block truncate font-semibold hover:underline">{j.repo.split('/')[1]}</Link>
          <p className="text-muted truncate text-sm">
            <span className="text-ink font-mono">{j.label}</span> · {WORDS[j.status]}
            {j.files.length > 1 && ` · ${j.files.length} files`}
          </p>
        </div>
        {isActive(j) && <Button look="quiet" aria-label="Pause" title="Pause" icon={<Pause size={17} />} onClick={() => act(`/${j.id}/pause`)} />}
        {j.status === 'paused' && <Button icon={<Play size={16} />} onClick={() => act(`/${j.id}/resume`)}>Resume</Button>}
        {j.status === 'failed' && <Button icon={<RotateCw size={16} />} onClick={() => act(`/${j.id}/resume`)}>Retry</Button>}
        {j.status === 'failed' ? (
          <Button look="quiet" aria-label="Remove" title="Remove" icon={<Trash2 size={17} />} onClick={() => act(`/${j.id}`, 'DELETE')} />
        ) : (
          <Button look="quiet" aria-label="Cancel" title="Cancel" icon={<X size={18} />} onClick={() => act(`/${j.id}/cancel`)} />
        )}
      </div>
      <div className="mt-3">
        <Meter
          label={`${j.repo} ${j.label}`}
          value={j.done_bytes / (j.total_bytes || 1)}
          tone={j.status === 'failed' ? 'bg-bad' : j.status === 'paused' || j.status === 'queued' ? 'bg-muted' : 'bg-accent'}
        />
        <p className="text-muted mt-2 text-xs">{details}</p>
        {j.error && <p role="alert" className="text-bad mt-1 text-sm">{j.error}</p>}
      </div>
    </li>
  )
}
