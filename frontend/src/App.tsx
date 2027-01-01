import { ArrowDownToLine, ChartColumn, HardDrive, Library as LibraryIcon, Link2, LogOut, MessageSquare, Search, Settings as SettingsIcon } from 'lucide-react'
import { NavLink, Route, Routes } from 'react-router'
import { api, isMoving, queryClient, useAuth, useDownloads, useStorage, useUser } from './api'
import { FEEDBACK } from './feedback'
import { bytes } from './format'
import { Cleanup } from './pages/Cleanup'
import { Downloads } from './pages/Downloads'
import { Leaderboard } from './pages/Leaderboard'
import { Library } from './pages/Library'
import { Links } from './pages/Links'
import { Login } from './pages/Login'
import { ModelPage } from './pages/Model'
import { ModelHub } from './pages/ModelHub'
import { Settings } from './pages/Settings'
import { SharePage } from './pages/Share'
import { Button, cx, Empty, Meter, Problem, Spinner } from './ui'

export function App() {
  return (
    <Routes>
      <Route path="/s/:token" element={<SharePage />} />
      <Route path="*" element={<Private />} />
    </Routes>
  )
}

function Private() {
  const auth = useAuth()
  if (auth.isPending) return <div className="p-8"><Spinner /></div>
  if (!auth.data) return <div className="mx-auto max-w-xl p-8"><Problem error={auth.error} retry={auth.refetch} /></div>
  if (!auth.data.user) return <Login setup={auth.data.needs_setup} />
  return (
    <div className="mx-auto flex min-h-dvh max-w-[90rem]">
      <Sidebar />
      <main className="min-w-0 grow px-4 pt-6 pb-24 sm:px-8 md:py-8">
        <Routes>
          <Route path="/" element={<ModelHub />} />
          <Route path="/m/:owner/:name" element={<ModelPage />} />
          <Route path="/leaderboard" element={<Leaderboard />} />
          <Route path="/library" element={<Library />} />
          <Route path="/library/cleanup" element={<Cleanup />} />
          <Route path="/downloads" element={<Downloads />} />
          <Route path="/links" element={<Links />} />
          <Route path="/settings" element={<Settings />} />
          <Route path="*" element={<Empty title="There is no page here">Use the menu to find your way back.</Empty>} />
        </Routes>
      </main>
    </div>
  )
}

const NAV = [
  { to: '/', label: 'Model Hub', icon: Search },
  { to: '/leaderboard', label: 'Leaderboard', icon: ChartColumn },
  { to: '/library', label: 'Library', icon: LibraryIcon },
  { to: '/downloads', label: 'Downloads', icon: ArrowDownToLine },
  { to: '/links', label: 'Links', icon: Link2 },
  { to: '/settings', label: 'Settings', icon: SettingsIcon },
]

export const Brand = () => (
  <span className="flex items-center gap-2.5 text-lg font-semibold tracking-tight">
    <img src="/icon.svg" alt="" width={28} height={28} /> ModelVault
  </span>
)

function Sidebar() {
  const user = useUser()
  const active = useDownloads().data?.filter(isMoving).length ?? 0
  const storage = useStorage().data
  return (
    <aside className="border-line bg-bg fixed inset-x-0 bottom-0 z-20 border-t md:sticky md:top-0 md:flex md:h-dvh md:w-56 md:shrink-0 md:flex-col md:border-t-0 md:border-r md:px-4 md:py-7">
      <div className="mb-8 hidden px-2 md:block"><Brand /></div>
      <nav className="flex justify-around md:flex-col md:gap-1">
        {NAV.map(({ to, label, icon: Icon }) => (
          <NavLink
            key={to}
            to={to}
            end={to === '/'}
            className={({ isActive: here }) =>
              cx(
                'relative flex flex-col items-center gap-1 rounded-md px-0.5 py-2.5 text-xs font-medium whitespace-nowrap max-[350px]:text-[11px] md:flex-row md:gap-3 md:px-2 md:py-2 md:text-sm',
                here ? 'text-accent md:bg-sunken md:text-ink' : 'text-muted hover:text-ink',
              )
            }
          >
            <Icon size={18} />
            {label}
            {to === '/downloads' && active > 0 && (
              <span className="bg-accent text-on-accent absolute top-1 right-1 min-w-5 rounded-full px-1.5 text-center text-xs leading-5 md:static md:ml-auto">
                {active}
              </span>
            )}
          </NavLink>
        ))}
      </nav>
      <div className="mt-auto hidden space-y-5 px-2 md:block">
        {storage && (
          <div className="text-xs">
            <div className="mb-2 flex items-center gap-2 font-medium"><HardDrive size={14} /> {bytes(storage.free)} free</div>
            <Meter
              label="Storage used"
              value={1 - storage.free / storage.total}
              tone={storage.free / storage.total < 0.08 ? 'bg-bad' : 'bg-accent'}
            />
            <p className="text-muted mt-2">{bytes(storage.models)} of models</p>
            {!storage.writable && <p className="text-bad mt-1">The models folder is read-only. Check PUID and PGID.</p>}
          </div>
        )}
        <a href={FEEDBACK} target="_blank" rel="noreferrer" className="text-muted hover:text-ink flex gap-2 text-xs">
          <MessageSquare size={14} className="mt-px shrink-0" /> Report a problem or suggest an idea
        </a>
        <div className="flex items-center text-sm">
          <span className="grow truncate font-medium">{user.username}</span>
          <Button look="quiet" aria-label="Sign out" title="Sign out" icon={<LogOut size={16} />} onClick={signOut} />
        </div>
      </div>
    </aside>
  )
}

export async function signOut() {
  await api('/auth/logout', 'POST').catch(() => {})
  queryClient.clear()
  location.assign('/')
}
