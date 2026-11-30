import { useEffect, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { useApi } from '../api'

interface Side { name: string; acc: number | null; failures: number; schema: number | null }
interface Bar { category: string; label: string; stage: string; a: number; b: number }
interface Win { label: string; a: number; b: number }
interface Cmp { a: Side; b: Side; bars: Bar[]; wins_a: Win[]; wins_b: Win[]; diff_acc: number | null; diff_failures: number }

const A_COLOR = '#2DD4BF'
const B_COLOR = '#FBBF24'

function Delta({ title, a, b, diff }: { title: string; a: string; b: string; diff: string }) {
  return (
    <div className="card p-4">
      <div className="muted text-xs uppercase tracking-wide font-semibold mb-2">{title}</div>
      <div className="flex items-baseline justify-between">
        <span className="text-2xl font-bold" style={{ color: A_COLOR }}>{a}</span>
        <span className="pill" style={{ background: 'var(--track)', color: 'var(--muted)' }}>{diff}</span>
        <span className="text-2xl font-bold" style={{ color: B_COLOR }}>{b}</span>
      </div>
    </div>
  )
}

export default function ComparePage() {
  const [sp] = useSearchParams()
  const ds = sp.get('ds') ?? 'SROIE'
  const eng = sp.get('eng') ?? 'paddleocr'
  const over = useApi<{ models: string[] }>(`/results/overview?ds=${ds}&engine=${eng}`)
  const models = over.data?.models ?? []
  const [a, setA] = useState<string>()
  const [b, setB] = useState<string>()
  useEffect(() => {
    if (models.length >= 2) { setA((x) => x ?? models[0]); setB((x) => x ?? models[1]) }
  }, [models])

  const path = a && b && a !== b ? `/results/compare?ds=${ds}&engine=${eng}&a=${encodeURIComponent(a)}&b=${encodeURIComponent(b)}` : null
  const { data, error, loading } = useApi<Cmp>(path)
  const maxBar = Math.max(1, ...(data?.bars ?? []).map((x) => Math.max(x.a, x.b)))

  return (
    <div>
      <h1 className="text-2xl font-bold">Compare models</h1>
      <p className="muted mt-1">Side-by-side failure profile on {ds} · {eng === 'paddleocr' ? 'PaddleOCR' : 'Tesseract'}</p>

      <div className="flex gap-3 mt-4">
        {([['A', a, setA, A_COLOR], ['B', b, setB, B_COLOR]] as const).map(([lab, val, set, col]) => (
          <label key={lab} className="text-sm">
            <span className="muted mr-2" style={{ color: col }}>Model {lab}</span>
            <select className="chip" value={val ?? ''} onChange={(e) => set(e.target.value)}>
              {models.map((m) => <option key={m} value={m}>{m}</option>)}
            </select>
          </label>
        ))}
      </div>

      {a === b && <p className="mt-4 muted">Pick two different models.</p>}
      {loading && path && <p className="muted mt-4">Loading…</p>}
      {error && <p className="mt-4" style={{ color: '#F87171' }}>{error}</p>}

      {data && a !== b && (
        <>
          <div className="grid grid-cols-3 gap-3 mt-4">
            <Delta title="All-fields accuracy" a={`${data.a.acc ?? '—'}%`} b={`${data.b.acc ?? '—'}%`}
              diff={data.diff_acc != null ? `${data.diff_acc > 0 ? 'A' : 'B'} +${Math.abs(data.diff_acc).toFixed(0)} pp` : '—'} />
            <Delta title="Total field failures" a={`${data.a.failures}`} b={`${data.b.failures}`}
              diff={`Δ ${data.diff_failures > 0 ? '+' : ''}${data.diff_failures}`} />
            <Delta title="Schema-valid output" a={`${data.a.schema ?? '—'}%`} b={`${data.b.schema ?? '—'}%`}
              diff={data.a.schema != null && data.b.schema != null ? `Δ ${(data.a.schema - data.b.schema).toFixed(0)} pp` : '—'} />
          </div>

          <div className="card p-4 mt-4">
            <h3 className="font-semibold mb-1">Failures per category — {data.a.name} vs {data.b.name}</h3>
            <p className="muted text-xs mb-3">Two bars per category. Smaller is better.</p>
            <div className="flex flex-col gap-3">
              {data.bars.map((x) => (
                <div key={x.category} className="grid grid-cols-[minmax(150px,200px)_1fr_80px] gap-3 items-center">
                  <div className="text-sm">{x.label}</div>
                  <div className="flex flex-col gap-1">
                    <div className="track"><div className="fill" style={{ width: `${(100 * x.a) / maxBar}%`, background: A_COLOR }} /></div>
                    <div className="track"><div className="fill" style={{ width: `${(100 * x.b) / maxBar}%`, background: B_COLOR }} /></div>
                  </div>
                  <div className="text-sm font-semibold tabular-nums flex justify-between">
                    <span style={{ color: A_COLOR }}>{x.a}</span><span style={{ color: B_COLOR }}>{x.b}</span>
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3 mt-4">
            {([['wins_a', data.a.name], ['wins_b', data.b.name]] as const).map(([key, name]) => {
              const wins = (data as unknown as Record<string, Win[]>)[key]
              return (
                <div key={key} className="card p-4">
                  <h3 className="font-semibold mb-2">{name} wins</h3>
                  {wins.length ? wins.map((w) => (
                    <div key={w.label} className="text-sm muted">• <b style={{ color: 'var(--text)' }}>{w.label}</b> — {w.a} vs {w.b}</div>
                  )) : <p className="muted text-sm">No material wins.</p>}
                </div>
              )
            })}
          </div>
        </>
      )}
    </div>
  )
}
