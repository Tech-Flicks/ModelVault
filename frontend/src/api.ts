import { QueryClient, useQuery } from '@tanstack/react-query'

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message)
  }
}

export async function api<T = { ok: true }>(path: string, method = 'GET', body?: unknown): Promise<T> {
  let r: Response
  try {
    r = await fetch(`/api${path}`, {
      method,
      headers: { 'X-ModelVault': '1', ...(body !== undefined && { 'Content-Type': 'application/json' }) },
      body: body === undefined ? undefined : JSON.stringify(body),
    })
  } catch {
    throw new ApiError(0, 'Could not reach ModelVault. Check that the container is running.')
  }
  const data = await r.json().catch(() => null)
  if (!r.ok) {
    if (r.status === 401 && !path.startsWith('/auth/') && !path.startsWith('/public/')) {
      queryClient.invalidateQueries({ queryKey: ['auth'] })
    }
    throw new ApiError(r.status, data?.detail ?? `Something went wrong (${r.status}).`)
  }
  return data
}

export const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 10_000,
      retry: (count, e) => count < 2 && (!(e instanceof ApiError) || e.status === 0 || e.status >= 502),
    },
  },
})

export interface User {
  id: number
  username: string
  role: 'admin' | 'member'
  prefs: { vram_gb?: number; ram_gb?: number; context?: number; chart?: Chart }
  created_at: number
}
/** What the leaderboard shows: a starting point, and what this person changed about it. */
export interface Chart {
  base: 'top' | 'open' | 'none'
  /** Limits the chart to what this person's machine can run. */
  fits?: 'any' | 'gpu' | 'memory'
  added: string[]
  removed: string[]
}
export interface AuthState {
  needs_setup: boolean
  user: User | null
  version: string
}
/** Artificial Analysis scores of the original model. */
export interface Scores {
  score: number
  coding: number | null
  agentic: number | null
  setting: string | null
  rank: number | null
  ranked: number
  name: string
  slug: string | null
  others: { setting: string | null; score: number }[]
}
export interface ScoreStatus {
  enabled: boolean
  models: number
  updated_at: number | null
  version: number | string | null
  error: string | null
}
/** What a model's context takes, in bytes: for every token, for the tokens up to its sliding window, and always. */
export interface ContextMemory {
  per_token: number
  window: number
  per_window_token: number
  fixed: number
}
export interface RankedModel {
  id: string
  name: string
  creator: string
  logo_org: string
  rank: number
  score: number
  coding: number | null
  agentic: number | null
  setting: string | null
  slug: string | null
  others: { setting: string | null; score: number }[]
  /** The most downloaded GGUF repository, when one was found. */
  repo: string | null
  /** Its complete quants of up to 8 bits, smallest first, and the projector loaded next to them. */
  quants: { quant: string; bits: number; size: number }[]
  projector: number
  /** Null when its file could not be read. */
  memory: ContextMemory | null
  /** The most tokens it can read. */
  context_length: number | null
}
export interface Leaderboard extends Omit<ScoreStatus, 'models'> {
  models: RankedModel[]
  /** Models not looked up on Hugging Face yet, and whether that is going on now. */
  unchecked: number
  checking: boolean
}
export interface ModelSummary {
  id: string
  owner: string
  name: string
  base_model: string | null
  aa: Scores | null
  logo_org: string
  downloads: number | null
  likes: number | null
  updated_at: string | null
  task: string | null
  license: string | null
  gated: boolean
  is_gguf: boolean
  params: number | null
  architecture: string | null
  context_length: number | null
}
export interface Variant {
  key: string
  name: string
  quant: string | null
  bits: number | null
  size: number
  shards: number
  complete: boolean
  /** Set when one part is a table that several quants share. */
  table_part?: string
  files: { path: string; size: number }[]
  format: 'gguf' | 'folder' | 'file'
  label: string
  /** Only for safetensors: what the folder is, where it is, how many files are weights, and ComfyUI's folder for a single file. */
  kind?: string
  root?: string
  weights?: number
  part?: string | null
}
export interface Companion extends Omit<Variant, 'kind'> {
  kind: 'vision' | 'draft' | 'table'
}
export interface Model extends ModelSummary {
  sha: string
  tags: string[]
  variants: Variant[]
  companions: Companion[]
  default_companions: string[]
  memory: ContextMemory | null
  url: string
}
export interface Job {
  id: number
  repo: string
  label: string
  logo_org: string | null
  status: 'queued' | 'downloading' | 'verifying' | 'paused' | 'completed' | 'failed' | 'cancelled'
  error: string | null
  total_bytes: number
  done_bytes: number
  checked_bytes?: number
  speed: number
  file?: string
  engine: 'xet' | 'http' | null
  username: string
  created_at: number
  finished_at: number | null
  /** Set while the download is waiting for this time, in Unix seconds. */
  start_at: number | null
  files: { path: string; size: number }[]
}
export interface LibraryItem {
  key: string
  format: Variant['format']
  /** For a safetensors folder: 'model', 'mistral', 'pipeline' or 'adapter'. */
  kind: string | null
  root: string | null
  /** Which of ComfyUI's model folders a single file belongs in. */
  part: string | null
  label: string
  /** How many of the shards are here. */
  parts: number
  folder: string
  name: string
  repo: string | null
  repo_guess: string | null
  logo_org: string | null
  quant: string | null
  size: number
  frees: number
  files: { path: string; size: number }[]
  shards: number
  complete: boolean
  downloading: boolean
  companions: { name: string; kind: string; size: number; files: { path: string; size: number }[] }[]
  added_at: number
  verified_at: number | null
  can_verify: boolean
  /** The name to ask for in the model servers that list it. */
  served: { name: string; by: string[] } | null
  info: { architecture?: string; name?: string; context_length?: number; params?: number; error?: string }
  check: { status: 'running' | 'ok' | 'bad' | 'error'; checked: number; total: number; bad: string[]; error?: string } | null
}
export interface DeletePlan {
  frees: number
  /** On disk under another name too, so deleting these models does not free it. */
  stays: number
  /** Share links that would stop working. */
  links: number
}
export interface DeleteResult {
  deleted: number
  freed: number
  failed: { name: string; error: string }[]
}
export interface Share {
  id: number
  token: string
  title: string
  logo_org: string | null
  files: number
  size: number
  protected: boolean
  expires_at: number | null
  expired: boolean
  downloads: number
  username: string
  created_at: number
  url: string | null
}
export interface Storage {
  total: number
  free: number
  models: number
  path: string
  writable: boolean
}

const ACTIVE = ['queued', 'downloading', 'verifying']
export const isActive = (j: Job) => ACTIVE.includes(j.status)
export const isScheduled = (j: Job) => j.status === 'queued' && j.start_at !== null
/** Running, or next in line. */
export const isMoving = (j: Job) => isActive(j) && !isScheduled(j)

export const useAuth = () => useQuery({ queryKey: ['auth'], queryFn: () => api<AuthState>('/auth/state') })
export const useUser = () => useAuth().data!.user!
export const useScores = () => useQuery({ queryKey: ['scores'], queryFn: () => api<ScoreStatus>('/scores'), staleTime: 60_000 })
export const useLeaderboard = () =>
  useQuery({
    queryKey: ['leaderboard'],
    queryFn: () => api<Leaderboard>('/leaderboard'),
    staleTime: 60_000,
    // Follow along while links are being found, or while the first list is on its way.
    refetchInterval: (q) => {
      const d = q.state.data
      return d?.checking || (d?.enabled && !d.models.length && !d.error) ? 4000 : false
    },
  })
export const useStorage = () =>
  useQuery({ queryKey: ['storage'], queryFn: () => api<Storage>('/storage'), refetchInterval: 30_000 })
export const useLibrary = () =>
  useQuery({
    queryKey: ['library'],
    queryFn: () => api<LibraryItem[]>('/library'),
    refetchInterval: (q) => (q.state.data?.some((i) => i.check?.status === 'running') ? 1000 : 30_000),
  })
export const useDownloads = () =>
  useQuery({
    queryKey: ['downloads'],
    queryFn: async () => {
      const before = queryClient.getQueryData<Job[]>(['downloads'])
      const jobs = await api<Job[]>('/downloads')
      const was = new Set(before?.filter((j) => j.status === 'completed').map((j) => j.id))
      if (before && jobs.some((j) => j.status === 'completed' && !was.has(j.id))) {
        queryClient.invalidateQueries({ queryKey: ['library'] })
        queryClient.invalidateQueries({ queryKey: ['storage'] })
      }
      return jobs
    },
    refetchInterval: (q) => (q.state.data?.some(isMoving) ? 1000 : 8000),
  })
