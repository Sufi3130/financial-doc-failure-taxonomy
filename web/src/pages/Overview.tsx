import { useSearchParams } from 'react-router-dom'
import { useApi, modelColor } from '../api'

interface Kpis {
  n_per_cell: number; n_models: number; overall_rate: number; total_failures: number
  n_categories: number; split: string; prompt: string; shots: number; ci: string
  best: { model: string; all_fields_acc: number | null } | null
}
interface Cat { category: string; label: string; stage: string; total: number; per_model: Record<string, number> }
interface AccRow { model: string; all_fields: number | null; schema_valid: number | null; [k: string]: unknown }
interface Overview { kpis: Kpis; categories: Cat[]; accuracy: AccRow[]; models: string[] }

function Tile({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="card p-4">
      <div className="muted text-xs uppercase tracking-wide font-semibold">{label}</div>
      <div className="text-2xl font-bold mt-1">{value}</div>
      {sub && <div className="muted text-xs mt-0.5">{sub}</div>}
    </div>
  )
}

export default function OverviewPage() {
  const [sp] = useSearchParams()
  const ds = sp.get('ds') ?? 'SROIE'
  const eng = sp.get('eng') ?? 'paddleocr'
  const { data, error, loading } = useApi<Overview>(`/results/overview?ds=${ds}&engine=${eng}`)

  if (loading) return <p className="muted">Loading…</p>
  if (error || !data) return <p style={{ color: '#F87171' }}>Could not load results: {error}</p>

  const k = data.kpis
  const split = k.split === 'full_test' ? `full test split (n=${k.n_per_cell})` : `${k.n_per_cell}-receipt subset`
  const maxCat = Math.max(1, ...data.categories.map((c) => c.total))
  const fields = ds === 'SROIE' ? ['company', 'date', 'address', 'total'] : ['total']
  const top3 = data.categories.slice(0, 3)
  const top3Share = k.total_failures ? Math.round((100 * top3.reduce((s, c) => s + c.total, 0)) / k.total_failures) : 0
  const ocrTotal = data.categories.filter((c) => c.stage === 'OCR').reduce((s, c) => s + c.total, 0)
  const ocrShare = k.total_failures ? Math.round((100 * ocrTotal) / k.total_failures) : 0
  const bestAcc = k.best?.all_fields_acc != null ? `${k.best.all_fields_acc.toFixed(0)}%` : ''

  return (
    <div>
      <h1 className="text-2xl font-bold">Overview</h1>
      <p className="muted mt-1">{ds} · {eng === 'paddleocr' ? 'PaddleOCR' : 'Tesseract'} · {split} · prompt {k.prompt} · {k.shots}-shot · {k.ci}</p>

      <p className="mt-4 leading-relaxed" style={{ maxWidth: 760 }}>
        This project runs the whole receipt-to-JSON pipeline on a local CPU — an image goes through
        OCR and a small, quantized language model, and nothing leaves the machine (so it stays
        GDPR-compliant). Its contribution is a <b>failure taxonomy</b>: every wrong field is traced to
        the stage that caused it — the OCR engine, or the model — and then to a finer cause. The
        numbers below are the measured results on <b>{ds}</b>.
      </p>

      <div className="card p-5 mt-4" style={{ maxWidth: 760 }}>
        <h3 className="font-semibold mb-2">What we found, and why it matters</h3>
        <ul className="flex flex-col gap-3 leading-relaxed">
          <li>
            <b>The best small model is not the largest.</b> On {ds} the most accurate is{' '}
            <span className="accent">{k.best?.model}</span>{bestAcc && <> ({bestAcc} all-fields)</>}, and it
            beats the bigger Phi-3. <span className="muted">So model family and training data matter more
            than parameter count at this scale — size is the wrong thing to optimise.</span>
          </li>
          <li>
            <b>OCR quality is the dominant lever.</b> <span className="accent">{ocrShare}%</span> of all
            failures here start in the OCR stage — the value was never read, so no model could recover it.{' '}
            <span className="muted">Spending effort on a stronger OCR engine helps more than swapping the
            language model.</span>
          </li>
          <li>
            <b>Some failures are intrinsic to the model.</b> Phi-3 sometimes "derails" into unusable output.
            A stricter prompt makes it worse and a JSON grammar can't stop it; only a retry-and-fallback does.{' '}
            <span className="muted">This is the point of the taxonomy — it separates a fixable prompt issue
            from a model's hard limit.</span>
          </li>
        </ul>
        <p className="muted mt-3 text-sm">
          In short: choose the model by family, not size; invest in OCR, not the model; and measure a
          model's intrinsic failures directly, because the cheap fixes don't remove them.
        </p>
      </div>

      <div className="grid grid-cols-4 gap-3 mt-5">
        <Tile label="Samples evaluated" value={`${k.n_per_cell}`} sub={`${k.n_models} models`} />
        <Tile label="Overall failure rate" value={`${k.overall_rate.toFixed(1)}%`} sub={`${k.total_failures} field failures`} />
        <Tile label="Failure categories" value={`${k.n_categories}`} sub="OCR + model stages" />
        <Tile label="Best model" value={k.best?.model ?? '—'} sub={k.best?.all_fields_acc != null ? `${k.best.all_fields_acc.toFixed(0)}% all-fields` : ''} />
      </div>

      {top3.length > 0 && k.total_failures > 0 && (
        <div className="mt-4 p-3 rounded-lg text-sm" style={{ background: 'var(--accent-soft)', color: 'var(--accent)' }}>
          The top three failure categories — <b>{top3.map((c) => c.label.toLowerCase()).join(', ')}</b> — account for <b>{top3Share}%</b> of all errors.
        </div>
      )}

      <div className="grid grid-cols-[1.3fr_1fr] gap-4 mt-5">
        <div className="card p-4">
          <h3 className="font-semibold mb-1">Failure rate by category</h3>
          <p className="muted text-xs mb-3">Failing field-instances · {eng === 'paddleocr' ? 'PaddleOCR' : 'Tesseract'} on {ds}</p>
          <div className="flex flex-col gap-2">
            {data.categories.map((c) => (
              <div key={c.category} className="grid grid-cols-[minmax(170px,210px)_1fr_42px] gap-2 items-center">
                <div className="text-sm flex items-center gap-2">
                  {c.label} <span className={'pill ' + (c.stage === 'OCR' ? 'pill-ocr' : 'pill-llm')}>{c.stage}</span>
                </div>
                <div className="track"><div className="fill" style={{ width: `${(100 * c.total) / maxCat}%`, background: c.stage === 'OCR' ? 'var(--amber)' : 'var(--accent)' }} /></div>
                <div className="muted text-right text-sm tabular-nums">{c.total}</div>
              </div>
            ))}
          </div>
        </div>

        <div className="card p-4 overflow-x-auto">
          <h3 className="font-semibold mb-1">Model accuracy</h3>
          <p className="muted text-xs mb-3">All-fields and per-field match % · {ds} · {k.ci}</p>
          <table>
            <thead><tr><th>Model</th><th>All</th><th>Schema</th>{fields.map((f) => <th key={f}>{f}</th>)}</tr></thead>
            <tbody>
              {data.accuracy.map((r) => (
                <tr key={r.model}>
                  <td><span style={{ color: modelColor(r.model) }}>●</span> {r.model}</td>
                  <td>{r.all_fields ?? '—'}</td>
                  <td>{r.schema_valid != null ? `${r.schema_valid}%` : '—'}</td>
                  {fields.map((f) => <td key={f}>{(r[`${f}`] as number | null) ?? '—'}</td>)}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  )
}
