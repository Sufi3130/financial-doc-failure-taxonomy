import { useEffect, useRef, useState } from 'react'

export async function api<T>(path: string): Promise<T> {
  const r = await fetch('/api' + path)
  if (!r.ok) throw new Error(`${r.status} ${await r.text()}`)
  return r.json() as Promise<T>
}

export async function apiPost<T>(path: string, body: unknown): Promise<T> {
  const isForm = body instanceof FormData  // let the browser set the multipart boundary
  const r = await fetch('/api' + path, {
    method: 'POST',
    headers: isForm ? undefined : { 'Content-Type': 'application/json' },
    body: isForm ? body : JSON.stringify(body),
  })
  if (!r.ok) throw new Error(`${r.status} ${await r.text()}`)
  return r.json() as Promise<T>
}

type JobState<T> = { status: 'idle' | 'running' | 'done' | 'error'; progress?: string; result?: T; error?: string }

// POST to a job endpoint, then poll /api/jobs/{id} until it finishes.
export function useJob<T>(endpoint: string) {
  const [state, setState] = useState<JobState<T>>({ status: 'idle' })
  const timer = useRef<number>(undefined)
  useEffect(() => () => clearTimeout(timer.current), [])
  const run = async (body: unknown) => {
    setState({ status: 'running' })
    try {
      const { job_id } = await apiPost<{ job_id: string }>(endpoint, body)
      const poll = async () => {
        const j = await api<{ status: string; progress?: string; result?: T; error?: string }>(`/jobs/${job_id}`)
        if (j.status === 'done') setState({ status: 'done', result: j.result })
        else if (j.status === 'error') setState({ status: 'error', error: j.error })
        else { setState({ status: 'running', progress: j.progress }); timer.current = setTimeout(poll, 600) }
      }
      poll()
    } catch (e) { setState({ status: 'error', error: String(e) }) }
  }
  return { ...state, run }
}

// Tiny data hook for the static GET pages (job polling comes with the live pages).
export function useApi<T>(path: string | null) {
  const [data, setData] = useState<T>()
  const [error, setError] = useState<string>()
  const [loading, setLoading] = useState(true)
  useEffect(() => {
    if (path === null) return
    let alive = true
    setLoading(true); setError(undefined)
    api<T>(path)
      .then((d) => alive && setData(d))
      .catch((e) => alive && setError(String(e)))
      .finally(() => alive && setLoading(false))
    return () => { alive = false }
  }, [path])
  return { data, error, loading }
}

// rough per-receipt model time on this CPU (seconds), for the time estimate
const PER_RECEIPT_S: Record<string, number> = { phi3: 45, 'qwen2.5-3b': 22, 'llama3.2-3b': 20 }
export function estimate(model: string, n?: number): string {
  const per = PER_RECEIPT_S[model] ?? 30
  if (n) return `~${Math.max(1, Math.ceil((90 + n * per) / 60))} min (${n} receipts)`
  return `~1.5 min warm-up, then ~${per}s per receipt`
}

export const MODEL_COLORS: Record<string, string> = {
  'Phi-3': '#2DD4BF',
  'Qwen2.5-3B': '#60A5FA',
  'Llama-3.2-3B': '#FBBF24',
  'Qwen2.5-VL-3B': '#C084FC',
}
export const modelColor = (m: string) => MODEL_COLORS[m] ?? 'var(--accent)'
