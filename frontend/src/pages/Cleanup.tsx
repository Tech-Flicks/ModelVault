import { keepPreviousData, useQuery } from '@tanstack/react-query'
import { ArrowLeft, Trash2 } from 'lucide-react'
import { useState } from 'react'
import { Link } from 'react-router'
import { api, type DeletePlan, type DeleteResult, type LibraryItem, queryClient, useLibrary, useStorage, useUser } from '../api'
import { ago, bytes, chipLabel } from '../format'
import { Button, cx, Dialog, Empty, Logo, PageTitle, Problem, Spinner, useAction, useToast } from '../ui'

const SORTS = {
  largest: { label: 'Largest first', by: (a: LibraryItem, b: LibraryItem) => b.size - a.size },
  oldest: { label: 'Oldest first', by: (a: LibraryItem, b: LibraryItem) => a.added_at - b.added_at },
}

const models = (n: number) => `${n} ${n === 1 ? 'model' : 'models'}`

/** The server works out what is freed, because quants can share a file and companions go with the last model. */
const usePlan = (keys: string[]) =>
  useQuery({
    queryKey: ['library', 'plan', keys],
    queryFn: () => api<DeletePlan>('/library/delete/preview', 'POST', { keys }),
    enabled: keys.length > 0,
    placeholderData: keepPreviousData,
  })

export function Cleanup() {
  const admin = useUser().role === 'admin'
  const { data: items, error, refetch } = useLibrary()
  const [picked, setPicked] = useState<ReadonlySet<string>>(new Set())
  const [sort, setSort] = useState<keyof typeof SORTS>('largest')
  const [confirming, setConfirming] = useState<LibraryItem[] | null>(null)
  // Models can go away or start updating while this page is open.
  const chosen = items?.filter((i) => picked.has(i.key) && !i.downloading) ?? []
  const plan = usePlan(chosen.map((i) => i.key))

  if (!admin) return <Empty title="Only admins can delete models">Ask an admin of this ModelVault to free up space.</Empty>
  if (error && !items) return <Problem error={error} retry={refetch} />
  if (!items) return <Spinner label="Reading the models folder" />

  const largest = Math.max(...items.map((i) => i.size), 1)
  const flip = (key: string) => {
    const next = new Set(picked)
    if (!next.delete(key)) next.add(key)
    setPicked(next)
  }

  return (
    <>
      <Link to="/library" className="text-muted hover:text-ink mb-3 inline-flex items-center gap-1.5 text-sm font-medium"><ArrowLeft size={15} /> Library</Link>
      <PageTitle title="Free up space">
        {items.length > 1 && (
          <select aria-label="Sort by" value={sort} onChange={(e) => setSort(e.target.value as keyof typeof SORTS)} className="field h-9 w-auto">
            {Object.entries(SORTS).map(([k, s]) => <option key={k} value={k}>{s.label}</option>)}
          </select>
        )}
      </PageTitle>
      <Disk />
      {items.length === 0 ? (
        <Empty title="There are no models to delete" />
      ) : (
        <ul className="panel divide-line divide-y overflow-hidden">
          {items.toSorted(SORTS[sort].by).map((i) => (
            <Row key={i.key} item={i} largest={largest} on={picked.has(i.key) && !i.downloading} flip={() => flip(i.key)} />
          ))}
        </ul>
      )}
      {chosen.length > 0 && (
        <div className="panel sticky bottom-20 z-10 mt-4 flex flex-wrap items-center gap-x-3 gap-y-2 p-3 pl-4 shadow-lg md:bottom-6">
          <div aria-live="polite" className="grow text-sm">
            <p className="font-medium">
              {models(chosen.length)} selected{plan.data && !plan.error && `, frees ${bytes(plan.data.frees)}`}
            </p>
            {plan.error ? <p className="text-bad">{plan.error.message}</p>
              : plan.data && plan.data.stays > 0 && <p className="text-muted">{bytes(plan.data.stays)} stays, because other files share it.</p>}
          </div>
          <div className="ml-auto flex gap-1">
            <Button look="quiet" onClick={() => setPicked(new Set())}>Clear</Button>
            <Button look="danger" icon={<Trash2 size={16} />} onClick={() => setConfirming(chosen)}>Delete</Button>
          </div>
        </div>
      )}
      {confirming && <DeleteDialog items={confirming} onClose={() => setConfirming(null)} />}
    </>
  )
}

function Disk() {
  const s = useStorage().data
  if (!s) return null
  const other = Math.max(0, s.total - s.free - s.models)
  const parts = [
    { label: 'Models', size: s.models, tone: 'bg-accent' },
    { label: 'Everything else', size: other, tone: 'bg-muted' },
    { label: 'Free', size: s.free, tone: 'bg-sunken' },
  ]
  return (
    <section aria-label="Disk" className="mb-6">
      <div aria-hidden className="bg-sunken flex h-3 gap-0.5 overflow-hidden rounded-full">
        {parts.slice(0, 2).map((p) => <div key={p.label} className={p.tone} style={{ width: `${(p.size / (s.total || 1)) * 100}%` }} />)}
      </div>
      <dl className="mt-3 flex flex-wrap gap-x-6 gap-y-1 text-sm">
        {parts.map((p) => (
          <div key={p.label} className="flex items-center gap-2">
            <span aria-hidden className={cx('border-line size-2.5 rounded-full border', p.tone)} />
            <dt className="text-muted">{p.label}</dt>
            <dd className="font-medium">{bytes(p.size)}</dd>
          </div>
        ))}
      </dl>
    </section>
  )
}

function Row({ item: i, largest, on, flip }: { item: LibraryItem; largest: number; on: boolean; flip: () => void }) {
  const shared = i.size - i.frees
  const width = (n: number) => ({ width: `${(n / largest) * 100}%` })
  const repo = i.repo ?? i.repo_guess
  const chip = chipLabel(i)
  return (
    <li>
      <label className={cx('flex items-center gap-4 p-4', i.downloading ? 'opacity-60' : 'cursor-pointer', on && 'bg-accent/10')}>
        <input type="checkbox" className="accent-accent size-4 shrink-0" checked={on} disabled={i.downloading} onChange={flip} />
        <Logo org={i.logo_org} size={36} />
        <span className="min-w-0 grow">
          <span className="flex items-center gap-2">
            <span className="truncate font-semibold" title={i.key}>{repo && i.format === 'gguf' ? repo.split('/')[1] : i.name}</span>
            {chip && <span className="bg-sunken shrink-0 rounded px-1.5 font-mono text-xs leading-5 font-medium">{chip}</span>}
            <span className="ml-auto shrink-0 pl-2 text-sm font-medium">{bytes(i.size)}</span>
          </span>
          <span aria-hidden className="bg-sunken mt-2 flex h-1.5 overflow-hidden rounded-full">
            <span className="bg-accent" style={width(i.frees)} />
            <span className="bg-accent opacity-40" style={width(shared)} />
          </span>
          <span className="text-muted mt-1.5 block text-xs">
            {[
              `added ${ago(i.added_at)}`,
              i.downloading && 'still downloading',
              !i.complete && !i.downloading && 'parts are missing, so it will not load',
              shared > 0 && `${bytes(shared)} is shared with other files`,
            ].filter(Boolean).join(' · ')}
          </span>
        </span>
      </label>
    </li>
  )
}

export function DeleteDialog({ items, onClose }: { items: LibraryItem[]; onClose: () => void }) {
  const { busy, run } = useAction()
  const toast = useToast()
  const [failed, setFailed] = useState<DeleteResult['failed']>([])
  const keys = items.map((i) => i.key)
  const plan = usePlan(keys)
  const many = items.length > 1

  const remove = () =>
    run(async () => {
      try {
        const r = await api<DeleteResult>('/library/delete', 'POST', { keys })
        if (r.deleted) toast(`${many ? `${models(r.deleted)} deleted` : 'Model deleted'}, ${bytes(r.freed)} freed`)
        if (r.failed.length) setFailed(r.failed)
        else onClose()
      } finally {
        queryClient.invalidateQueries({ queryKey: ['library'] })
        queryClient.invalidateQueries({ queryKey: ['storage'] })
      }
    })

  if (failed.length) {
    return (
      <Dialog title="Some files could not be deleted" onClose={onClose}>
        <ul className="max-h-72 space-y-3 overflow-y-auto text-sm">
          {failed.map((f) => <li key={f.name}><b className="font-mono break-all">{f.name}</b><br />{f.error}</li>)}
        </ul>
        <div className="mt-5 flex justify-end"><Button onClick={onClose}>Close</Button></div>
      </Dialog>
    )
  }
  return (
    <Dialog title={many ? `Delete ${models(items.length)}?` : 'Delete this model?'} onClose={onClose}>
      <ul className="border-line divide-line max-h-60 divide-y overflow-y-auto rounded-md border text-sm">
        {items.map((i) => (
          <li key={i.key} className="flex items-baseline gap-3 px-3 py-2">
            <span className="min-w-0 grow font-mono text-xs break-all" title={i.key}>{i.name}</span>
            <span className="text-muted shrink-0">{bytes(i.size)}</span>
          </li>
        ))}
      </ul>
      <div className="mt-4 space-y-1 text-sm">
        {plan.error ? <p role="alert" className="text-bad">{plan.error.message}</p> : !plan.data ? <p className="text-muted">Working out how much this frees</p> : (
          <>
            <p>This removes {many ? 'them' : 'it'} from the NAS for good and frees <b>{bytes(plan.data.frees)}</b>.</p>
            {plan.data.stays > 0 && <p>{bytes(plan.data.stays)} stays, because other files share it.</p>}
            {plan.data.links > 0 && <p>{plan.data.links === 1 ? '1 share link stops' : `${plan.data.links} share links stop`} working.</p>}
          </>
        )}
      </div>
      <div className="mt-5 flex justify-end gap-2">
        <Button onClick={onClose}>{many ? 'Keep them' : 'Keep it'}</Button>
        <Button look="danger" busy={busy} disabled={!plan.data || !!plan.error} icon={<Trash2 size={16} />} onClick={remove}>
          {many ? `Delete ${models(items.length)}` : 'Delete model'}
        </Button>
      </div>
    </Dialog>
  )
}
