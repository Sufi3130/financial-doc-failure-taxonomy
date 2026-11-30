import { useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { useApi } from '../api'

interface Row {
  receipt_id: string; field: string; engine: string; model: string
  reviewed_category: string; ocr_subkind: string; note: string
}
interface SubKind { subkind: string; label: string; count: number }
interface Browse {
  rows: Row[]
  filters: { engines: string[]; models: string[]; categories: string[] }
  subkinds: SubKind[]
}

const ANY = '(any)'

export default function BrowsePage() {
  const [sp] = useSearchParams()
  const ds = sp.get('ds') ?? 'SROIE'
  const [engine, setEngine] = useState(ANY)
  const [model, setModel] = useState(ANY)
  const [category, setCategory] = useState(ANY)

  const q = new URLSearchParams({ ds })
  if (engine !== ANY) q.set('engine', engine)
  if (model !== ANY) q.set('model', model)
  if (category !== ANY) q.set('category', category)
  const { data, loading, error } = useApi<Browse>(`/results/browse?${q.toString()}`)

  const maxSub = Math.max(1, ...(data?.subkinds ?? []).map((s) => s.count))
  const sel = (val: string, set: (v: string) => void, opts: string[]) => (
    <select className="chip" value={val} onChange={(e) => set(e.target.value)}>
      {[ANY, ...opts].map((o) => <option key={o} value={o}>{o}</option>)}
    </select>
  )

  return (
    <div>
      <h1 className="text-2xl font-bold">Browse failures</h1>
      <p className="muted mt-1">Reviewed failure cases from the 50-case manual review on {ds}.</p>

      {error && <p style={{ color: '#F87171' }} className="mt-4">{error}</p>}
      {loading && <p className="muted mt-4">Loading…</p>}

      {data && (
        <>
          <div className="flex gap-3 mt-4 items-center">
            <span className="muted text-sm">Filter:</span>
            {sel(engine, setEngine, data.filters.engines)}
            {sel(model, setModel, data.filters.models)}
            {sel(category, setCategory, data.filters.categories)}
          </div>

          {data.subkinds.length > 0 && (
            <div className="card p-4 mt-4">
              <h3 className="font-semibold mb-1">OCR sub-kinds in the reviewed cases</h3>
              <p className="muted text-xs mb-3">Manual-review refinement of value_not_in_ocr (not an automatic count).</p>
              <div className="flex flex-col gap-2">
                {data.subkinds.map((s) => (
                  <div key={s.subkind} className="grid grid-cols-[180px_1fr_80px] gap-3 items-center">
                    <div className="text-sm">{s.label}</div>
                    <div className="track"><div className="fill" style={{ width: `${(100 * s.count) / maxSub}%`, background: 'var(--amber)' }} /></div>
                    <div className="muted text-sm text-right">{s.count} case(s)</div>
                  </div>
                ))}
              </div>
            </div>
          )}

          <p className="muted text-sm mt-4">Showing {data.rows.length} reviewed cases.</p>
          <div className="grid grid-cols-3 gap-3 mt-2">
            {data.rows.map((r, i) => {
              const ocr = r.reviewed_category.includes('value_not_in_ocr')
              return (
                <div key={i} className="card p-3">
                  <div className="flex justify-between items-center mb-1">
                    <span className="pill" style={{ background: 'var(--track)', color: 'var(--muted)' }}>#{r.receipt_id.slice(0, 12)}</span>
                    <span className={'pill ' + (ocr ? 'pill-ocr' : 'pill-llm')}>{ocr ? 'OCR' : 'LLM'}</span>
                  </div>
                  <div className="text-sm"><b>{r.field}</b> · {r.engine} · {r.model}</div>
                  <div className="text-sm mt-0.5"><code style={{ color: 'var(--accent)' }}>{r.reviewed_category}</code></div>
                  {ocr && r.ocr_subkind && <div className="text-xs muted mt-0.5">sub-kind: <code>{r.ocr_subkind}</code></div>}
                  <p className="muted text-xs mt-1 leading-relaxed">{r.note.slice(0, 240)}{r.note.length > 240 ? '…' : ''}</p>
                </div>
              )
            })}
          </div>
        </>
      )}
    </div>
  )
}
