import { Check, Copy, LoaderCircle, X } from 'lucide-react'
import {
  type ButtonHTMLAttributes,
  createContext,
  type ReactNode,
  useCallback,
  useContext,
  useEffect,
  useRef,
  useState,
} from 'react'

export const cx = (...parts: (string | false | null | undefined)[]) => parts.filter(Boolean).join(' ')

const LOOKS = {
  primary: 'bg-accent text-on-accent hover:opacity-90',
  plain: 'border border-line bg-surface hover:bg-sunken',
  quiet: 'text-muted hover:bg-sunken hover:text-ink',
  danger: 'border border-line bg-surface text-bad hover:bg-sunken',
}
type ButtonProps = ButtonHTMLAttributes<HTMLButtonElement> & { look?: keyof typeof LOOKS; busy?: boolean; icon?: ReactNode }

export function Button({ look = 'plain', busy, icon, children, className, disabled, ...rest }: ButtonProps) {
  return (
    <button
      type="button"
      disabled={disabled || busy}
      className={cx(
        'inline-flex h-9 shrink-0 items-center justify-center gap-2 rounded-md text-sm font-medium whitespace-nowrap transition-colors disabled:opacity-50',
        children ? 'px-3.5' : 'w-9',
        LOOKS[look],
        className,
      )}
      {...rest}
    >
      {busy ? <LoaderCircle size={16} className="animate-spin" /> : icon}
      {children}
    </button>
  )
}

export const Spinner = ({ label = 'Loading' }: { label?: string }) => (
  <div role="status" className="text-muted flex items-center gap-2 py-10 text-sm">
    <LoaderCircle size={16} className="animate-spin" /> {label}
  </div>
)

export const Problem = ({ error, retry }: { error: unknown; retry?: () => void }) => (
  <div role="alert" className="panel flex flex-wrap items-center gap-3 p-4 text-sm">
    <p className="grow">{error instanceof Error ? error.message : String(error)}</p>
    {retry && <Button onClick={retry}>Try again</Button>}
  </div>
)

export const Empty = ({ title, children }: { title: string; children?: ReactNode }) => (
  <div className="border-line rounded-lg border border-dashed px-6 py-14 text-center">
    <h2 className="font-semibold">{title}</h2>
    <div className="text-muted mx-auto mt-1 max-w-md text-sm">{children}</div>
  </div>
)

export const PageTitle = ({ title, children }: { title: string; children?: ReactNode }) => (
  <header className="mb-6 flex flex-wrap items-center gap-3">
    <h1 className="grow text-2xl font-semibold tracking-tight">{title}</h1>
    {children}
  </header>
)

/** The avatar of whoever made the model, or its initial when there is none. */
export function Logo({ org, src, size = 40 }: { org: string | null; src?: string; size?: number }) {
  const [failed, setFailed] = useState(false)
  const url = src ?? (org ? `/api/hub/logo/${encodeURIComponent(org)}` : null)
  useEffect(() => setFailed(false), [url])
  const box = { width: size, height: size, borderRadius: size * 0.22 }
  if (!url || failed) {
    return (
      <span
        aria-hidden
        style={{ ...box, fontSize: size * 0.42 }}
        className="bg-sunken text-muted flex shrink-0 items-center justify-center font-semibold uppercase"
      >
        {(org ?? '?')[0]}
      </span>
    )
  }
  return (
    <img
      src={url}
      alt=""
      loading="lazy"
      style={box}
      className="bg-sunken shrink-0 object-cover"
      onError={() => setFailed(true)}
    />
  )
}

export const Meter = ({ value, tone = 'bg-accent', label }: { value: number; tone?: string; label: string }) => (
  <div
    role="progressbar"
    aria-label={label}
    aria-valuenow={Math.round(value * 100)}
    aria-valuemin={0}
    aria-valuemax={100}
    className="bg-sunken h-1.5 overflow-hidden rounded-full"
  >
    <div className={cx('h-full rounded-full transition-[width] duration-700', tone)} style={{ width: `${Math.min(1, value) * 100}%` }} />
  </div>
)

export function Dialog({ title, onClose, children }: { title: string; onClose: () => void; children: ReactNode }) {
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    ref.current?.showModal()
  }, [])
  return (
    <dialog
      ref={ref}
      aria-label={title}
      onClose={onClose}
      onClick={(e) => e.target === ref.current && ref.current.close()}
      className="bg-surface text-ink border-line m-auto w-[min(34rem,calc(100vw-2rem))] rounded-xl border p-0"
    >
      <div className="p-5 sm:p-6">
        <div className="mb-4 flex items-start gap-3">
          <h2 className="grow text-lg font-semibold break-words">{title}</h2>
          <Button look="quiet" aria-label="Close" icon={<X size={18} />} onClick={() => ref.current?.close()} />
        </div>
        {children}
      </div>
    </dialog>
  )
}

export async function copyText(text: string): Promise<boolean> {
  // The clipboard API needs HTTPS, and most NAS addresses are plain HTTP.
  if (navigator.clipboard && window.isSecureContext) {
    try {
      await navigator.clipboard.writeText(text)
      return true
    } catch {
      /* fall through to the old way */
    }
  }
  const area = document.createElement('textarea')
  area.value = text
  area.style.cssText = 'position:fixed;opacity:0'
  // Inside a modal dialog everything outside it is inert, so the field has to live in there.
  const host = document.querySelector('dialog[open]') ?? document.body
  host.append(area)
  area.select()
  const ok = document.execCommand('copy')
  area.remove()
  return ok
}

export function CopyButton({ text, children, look }: { text: string; children?: ReactNode; look?: ButtonProps['look'] }) {
  const [done, setDone] = useState(false)
  const toast = useToast()
  return (
    <Button
      look={look}
      aria-label={children ? undefined : 'Copy'}
      icon={done ? <Check size={16} /> : <Copy size={16} />}
      onClick={async () => {
        if (await copyText(text)) {
          setDone(true)
          setTimeout(() => setDone(false), 1500)
        } else toast('Your browser blocked copying. Select the text and copy it yourself.', true)
      }}
    >
      {children && (done ? 'Copied' : children)}
    </Button>
  )
}

export const Field = ({ label, hint, children }: { label: string; hint?: ReactNode; children: ReactNode }) => (
  <label className="block">
    <span className="mb-1.5 block text-sm font-medium">{label}</span>
    {children}
    {hint && <span className="text-muted mt-1.5 block text-xs">{hint}</span>}
  </label>
)

/** One topic on the settings page. */
export const Section = ({ title, about, children }: { title: string; about?: ReactNode; children: ReactNode }) => (
  <section className="border-line grid gap-4 border-t py-8 first-of-type:border-t-0 first-of-type:pt-0 lg:grid-cols-[16rem_1fr] lg:gap-10">
    <div>
      <h2 className="font-semibold">{title}</h2>
      {about && <p className="text-muted mt-1 text-sm">{about}</p>}
    </div>
    <div className="max-w-xl">{children}</div>
  </section>
)

type Toast = (message: string, bad?: boolean) => void
const ToastContext = createContext<Toast>(() => {})
export const useToast = () => useContext(ToastContext)

export function ToastHost({ children }: { children: ReactNode }) {
  const [items, setItems] = useState<{ id: number; message: string; bad?: boolean }[]>([])
  const show = useCallback<Toast>((message, bad) => {
    const id = Math.random()
    setItems((all) => [...all.slice(-2), { id, message, bad }])
    setTimeout(() => setItems((all) => all.filter((t) => t.id !== id)), bad ? 8000 : 4000)
  }, [])
  return (
    <ToastContext value={show}>
      {children}
      <div aria-live="polite" className="pointer-events-none fixed inset-x-4 bottom-20 z-50 flex flex-col items-center gap-2 md:bottom-6">
        {items.map((t) => (
          <div key={t.id} className={cx('bg-ink text-bg max-w-lg rounded-md px-4 py-2.5 text-sm shadow-lg', t.bad && 'border-l-4 border-l-bad')}>
            {t.message}
          </div>
        ))}
      </div>
    </ToastContext>
  )
}

/** Artificial Analysis asks for a visible credit wherever its scores appear. */
export const ScoreCredit = ({ slug }: { slug?: string | null }) => (
  <a
    href={`https://artificialanalysis.ai/${slug ? `models/${encodeURIComponent(slug)}` : ''}`}
    target="_blank"
    rel="noreferrer"
    className="text-accent underline"
  >
    Artificial Analysis
  </a>
)

/** Run a change, then tell the user how it went. */
export function useAction() {
  const toast = useToast()
  const [busy, setBusy] = useState(false)
  const run = async (work: () => Promise<unknown>, done?: string) => {
    setBusy(true)
    try {
      await work()
      if (done) toast(done)
      return true
    } catch (e) {
      toast(e instanceof Error ? e.message : String(e), true)
      return false
    } finally {
      setBusy(false)
    }
  }
  return { busy, run }
}
