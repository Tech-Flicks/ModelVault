import { useQuery } from '@tanstack/react-query'
import { ArrowUpCircle, Download, Link2, ShieldCheck, Terminal, Trash2 } from 'lucide-react'
import { useState } from 'react'
import { Link, useNavigate } from 'react-router'
import { api, type LibraryItem, queryClient, type Share, useLibrary, useStorage, useUser } from '../api'
import { ago, bytes, context, params } from '../format'
import { Button, CopyButton, cx, Dialog, Empty, Field, Logo, PageTitle, Problem, Spinner, useAction } from '../ui'
import { shareUrl } from './Links'

type Open = { kind: 'share' | 'run' | 'delete' | 'files'; item: LibraryItem } | null
interface Update { key: string; repo: string; remote_key: string; companions: string[] }

export function Library() {
  const { data: items, error, refetch } = useLibrary()
  const used = useStorage().data?.models
  const [open, setOpen] = useState<Open>(null)
  const [filter, setFilter] = useState('')
  const updates = useQuery({ queryKey: ['updates'], queryFn: () => api<{ checked_at: number | null; updates: Update[] }>('/library/updates/latest') })
  const found = updates.data?.updates
  const { busy, run } = useAction()
  if (error && !items) return <Problem error={error} retry={refetch} />
  if (!items) return <Spinner label="Reading the models folder" />

  const shown = items.filter((i) => `${i.folder} ${i.name}`.toLowerCase().includes(filter.toLowerCase()))
  const checkUpdates = () =>
    run(async () => {
      await api('/library/updates')
      await updates.refetch()
    })

  return (
    <>
      <PageTitle title="Library">
        {items.length > 0 && (
          <>
            <input type="search" aria-label="Filter your models" placeholder="Filter" value={filter} onChange={(e) => setFilter(e.target.value)} className="field h-9 w-40" />
            <Button icon={<ArrowUpCircle size={16} />} busy={busy} onClick={checkUpdates}>Check for updates</Button>
          </>
        )}
      </PageTitle>
      {items.length === 0 ? (
        <Empty title="Your vault is empty">
          Download a model from the <Link to="/" className="text-accent underline">store</Link>, or copy GGUF files into the models folder. Both show up here.
        </Empty>
      ) : (
        <>
          <p className="text-muted mb-4 text-sm">
            {items.length} {items.length === 1 ? 'model' : 'models'}{used !== undefined && `, ${bytes(used)}`}.
            {updates.data?.checked_at && ` ${found?.length ? `${found.length} can be updated` : 'Everything is up to date'}, checked ${ago(updates.data.checked_at)}.`}
          </p>
          <ul className="space-y-3">
            {shown.map((i) => <Row key={i.key} item={i} update={found?.find((u) => u.key === i.key)} open={setOpen} />)}
          </ul>
          {!shown.length && <Empty title={`Nothing matches “${filter}”`} />}
        </>
      )}
      {open?.kind === 'share' && <ShareDialog item={open.item} onClose={() => setOpen(null)} />}
      {open?.kind === 'run' && <RunDialog item={open.item} onClose={() => setOpen(null)} />}
      {open?.kind === 'delete' && <DeleteDialog item={open.item} onClose={() => setOpen(null)} />}
      {open?.kind === 'files' && <FilesDialog item={open.item} onClose={() => setOpen(null)} />}
    </>
  )
}

function Row({ item: i, update, open }: { item: LibraryItem; update?: Update; open: (o: Open) => void }) {
  const admin = useUser().role === 'admin'
  const navigate = useNavigate()
  const { run } = useAction()
  const repo = i.repo ?? i.repo_guess
  const facts = [bytes(i.size), params(i.info.params), i.info.context_length && `${context(i.info.context_length)} context`, `added ${ago(i.added_at)}`]
  const usable = i.complete && !i.downloading

  const verify = () =>
    run(async () => {
      await api('/library/check', 'POST', { key: i.key })
      await queryClient.invalidateQueries({ queryKey: ['library'] })
    })
  const applyUpdate = () =>
    run(async () => {
      await api('/downloads', 'POST', { repo: update!.repo, variants: [update!.remote_key], companions: update!.companions })
      queryClient.invalidateQueries({ queryKey: ['downloads'] })
      queryClient.invalidateQueries({ queryKey: ['updates'] })
      navigate('/downloads')
    })

  return (
    <li className="panel flex flex-wrap items-center gap-x-4 gap-y-3 p-4">
      <Logo org={i.logo_org} size={44} />
      <div className="min-w-0 grow basis-60">
        <div className="flex items-center gap-2">
          <h2 className="truncate font-semibold" title={i.key}>
            {repo ? <Link to={`/m/${repo}`} className="hover:underline">{repo.split('/')[1]}</Link> : i.name}
          </h2>
          {i.quant && <span className="bg-sunken shrink-0 rounded px-1.5 font-mono text-xs leading-5 font-medium">{i.quant}</span>}
        </div>
        <p className="text-muted mt-0.5 text-sm">{facts.filter(Boolean).join(' · ')}{i.companions.some((c) => c.kind === 'vision') && ' · image input'}</p>
        <Condition item={i} />
      </div>
      <div className="flex flex-wrap items-center gap-1">
        {update && <Button look="primary" icon={<ArrowUpCircle size={16} />} onClick={applyUpdate}>Update</Button>}
        {usable && <Button icon={<Link2 size={16} />} onClick={() => open({ kind: 'share', item: i })}>Share</Button>}
        {usable && <Button look="quiet" aria-label="How to run" title="How to run" icon={<Terminal size={17} />} onClick={() => open({ kind: 'run', item: i })} />}
        <Button look="quiet" aria-label="Files" title="Files, and download to this device" icon={<Download size={17} />} onClick={() => open({ kind: 'files', item: i })} />
        {i.can_verify && <Button look="quiet" aria-label="Check integrity" title="Check integrity" disabled={i.check?.status === 'running'} icon={<ShieldCheck size={17} />} onClick={verify} />}
        {admin && <Button look="quiet" aria-label="Delete" title="Delete" icon={<Trash2 size={17} />} onClick={() => open({ kind: 'delete', item: i })} />}
      </div>
    </li>
  )
}

function Condition({ item: i }: { item: LibraryItem }) {
  const c = i.check
  const [text, tone] =
    c?.status === 'running' ? [`Checking the files, ${Math.round((c.checked / (c.total || 1)) * 100)}%`, 'text-muted']
    : c?.status === 'bad' ? [`Damaged: ${c.bad.map((p) => p.split('/').at(-1)).join(', ')}. Delete the model and download it again.`, 'text-bad']
    : c?.status === 'error' ? [`Could not read the files: ${c.error}`, 'text-bad']
    : i.downloading ? ['Still downloading', 'text-muted']
    : !i.complete ? [`${i.files.length} of ${i.shards} parts are here, so this model will not load`, 'text-bad']
    : i.info.error ? [`This may not be a working model: ${i.info.error}`, 'text-warn']
    : c?.status === 'ok' ? ['Files match the originals', 'text-accent']
    : ['', '']
  return text ? <p className={cx('mt-1 text-sm', tone)}>{text}</p> : null
}

function ShareDialog({ item, onClose }: { item: LibraryItem; onClose: () => void }) {
  const [days, setDays] = useState('7')
  const [password, setPassword] = useState('')
  const [share, setShare] = useState<Share | null>(null)
  const { busy, run } = useAction()
  const create = () =>
    run(async () => {
      setShare(await api<Share>('/shares', 'POST', { key: item.key, days: Number(days) || null, password: password || null }))
      queryClient.invalidateQueries({ queryKey: ['shares'] })
    })
  if (share) {
    return (
      <Dialog title="Your link is ready" onClose={onClose}>
        <div className="flex gap-2">
          <input readOnly value={shareUrl(share)} aria-label="Share link" className="field font-mono" onFocus={(e) => e.target.select()} />
          <CopyButton text={shareUrl(share)} look="primary">Copy</CopyButton>
        </div>
        <p className="text-muted mt-3 text-sm">
          Anyone with this link{share.protected && ' and the password'} can download the {share.files === 1 ? 'file' : `${share.files} files`}, as long as they can reach this address.
          You can remove it under Links.
        </p>
      </Dialog>
    )
  }
  return (
    <Dialog title={`Share ${item.name}`} onClose={onClose}>
      <form className="space-y-4" onSubmit={(e) => { e.preventDefault(); create() }}>
        <Field label="Works for">
          <select value={days} onChange={(e) => setDays(e.target.value)} className="field">
            <option value="1">1 day</option>
            <option value="7">7 days</option>
            <option value="30">30 days</option>
            <option value="0">Until I remove it</option>
          </select>
        </Field>
        <Field label="Password" hint="Optional. Leave empty to let anyone with the link in.">
          <input type="text" value={password} onChange={(e) => setPassword(e.target.value)} className="field" autoComplete="off" />
        </Field>
        <Button type="submit" look="primary" busy={busy} icon={<Link2 size={16} />}>Create link</Button>
      </form>
    </Dialog>
  )
}

function RunDialog({ item, onClose }: { item: LibraryItem; onClose: () => void }) {
  const [root, setRoot] = useState(localStorage.getItem('modelsRoot') ?? '/path/to/models')
  const base = root.replace(/[\\/]+$/, '')
  const path = (p: string) => `${base}/${p}`
  const model = path(item.files[0].path)
  const vision = item.companions.find((c) => c.kind === 'vision')
  const tag = item.name.toLowerCase().replace(/[^a-z0-9.]+/g, '-')
  const llama = [`llama-server -m "${model}"`, vision && `--mmproj "${path(vision.files[0].path)}"`, '-c 8192 -ngl 99 --port 8081'].filter(Boolean).join(' \\\n  ')
  return (
    <Dialog title={`Run ${item.name}`} onClose={onClose}>
      <div className="space-y-5">
        <Field label="Where your computer sees the models folder" hint="Saved in this browser.">
          <input className="field font-mono" value={root} onChange={(e) => { setRoot(e.target.value); localStorage.setItem('modelsRoot', e.target.value) }} />
        </Field>
        <Snippet title="llama.cpp" text={llama} />
        {item.shards === 1 && !vision && (
          <Snippet title="Ollama" text={`echo 'FROM ${model}' > Modelfile\nollama create ${tag} -f Modelfile\nollama run ${tag}`} />
        )}
        <p className="text-muted text-sm">
          <b className="text-ink font-medium">LM Studio:</b> set its models folder to <code className="font-mono">{base}</code>. ModelVault uses the same publisher/model layout, so everything appears by itself.
        </p>
      </div>
    </Dialog>
  )
}

const Snippet = ({ title, text }: { title: string; text: string }) => (
  <div>
    <div className="mb-1.5 flex items-center"><h3 className="grow text-sm font-medium">{title}</h3><CopyButton text={text} look="quiet">Copy</CopyButton></div>
    <pre className="bg-sunken overflow-x-auto rounded-md p-3 font-mono text-xs leading-relaxed">{text}</pre>
  </div>
)

const FilesDialog = ({ item, onClose }: { item: LibraryItem; onClose: () => void }) => (
  <Dialog title={item.name} onClose={onClose}>
    <p className="text-muted mb-3 text-sm">These are plain files in your models folder. You can also save them to this device.</p>
    <ul className="divide-line divide-y">
      {[...item.files, ...item.companions.flatMap((c) => c.files)].map((f) => (
        <li key={f.path} className="flex items-center gap-3 py-2.5 text-sm">
          <span className="min-w-0 grow font-mono text-xs break-all">{f.path}</span>
          <span className="text-muted shrink-0">{bytes(f.size)}</span>
          <a href={`/api/library/file?path=${encodeURIComponent(f.path)}`} download className="text-accent shrink-0 font-medium">Save</a>
        </li>
      ))}
    </ul>
  </Dialog>
)

function DeleteDialog({ item, onClose }: { item: LibraryItem; onClose: () => void }) {
  const { busy, run } = useAction()
  const remove = async () => {
    const ok = await run(async () => {
      await api('/library/delete', 'POST', { key: item.key })
      queryClient.invalidateQueries({ queryKey: ['library'] })
      queryClient.invalidateQueries({ queryKey: ['storage'] })
    }, 'Model deleted')
    if (ok) onClose()
  }
  return (
    <Dialog title="Delete this model?" onClose={onClose}>
      <p className="text-sm">
        <b className="font-mono break-all">{item.name}</b> is removed from the NAS and {bytes(item.frees)} is freed.{item.frees < item.size && ' The part it shares with another quant stays.'} Links to it stop working.
      </p>
      <div className="mt-5 flex justify-end gap-2">
        <Button onClick={onClose}>Keep it</Button>
        <Button look="danger" busy={busy} icon={<Trash2 size={16} />} onClick={remove}>Delete model</Button>
      </div>
    </Dialog>
  )
}
