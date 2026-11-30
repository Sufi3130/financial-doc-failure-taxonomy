import { useRef, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { useApi, useJob, estimate } from '../api'
import Progress from '../components/Progress'

interface Summary {
  receipts: number; errors: number
  all_fields_normalized_acc: number | null
  all_fields_normalized_acc_ci95: [number, number] | null
  schema: { schema_valid_rate: number }
  fields: Record<string, { normalized_acc: number }>
}
interface EvalResult {
  summaries: Record<string, Summary>
  counts: Record<string, Record<string, number>>
  n: number
  messages?: string[]
}

function Results({ r, vlm }: { r: EvalResult; vlm?: boolean }) {
  return (
    <>
      {r.messages && r.messages.length > 0 && (
        <div className="card p-3 mt-3 text-sm" style={{ borderColor: 'var(--amber)' }}>
          {r.messages.map((m, i) => <div key={i} className="muted">• {m}</div>)}
        </div>
      )}
      {Object.entries(r.summaries).map(([e, s]) => {
        const ci = s.all_fields_normalized_acc_ci95
        const cat = Object.entries(r.counts).find(([k]) => k.endsWith('/' + e))?.[1] ?? {}
        return (
          <div key={e} className="card p-4 mt-4">
            <h3 className="font-semibold mb-2">Results — {e}  <span className="muted font-normal">· {r.n} receipts</span></h3>
            <div className="flex gap-6 flex-wrap">
              <div><div className="muted text-xs">ALL FIELDS</div><div className="text-xl font-bold">{s.all_fields_normalized_acc ?? '—'}%{ci && <span className="muted text-xs"> [{ci[0]}–{ci[1]}]</span>}</div></div>
              <div><div className="muted text-xs">SCHEMA-VALID</div><div className="text-xl font-bold">{s.schema.schema_valid_rate}%</div></div>
              <div><div className="muted text-xs">ERRORS</div><div className="text-xl font-bold">{s.errors}</div></div>
            </div>
            <div className="grid grid-cols-2 gap-4 mt-3">
              <div>
                <h4 className="text-sm font-semibold mb-1">Per-field accuracy</h4>
                <table><tbody>{Object.entries(s.fields).map(([f, v]) => <tr key={f}><td>{f}</td><td className="text-right">{v.normalized_acc}%</td></tr>)}</tbody></table>
              </div>
              <div>
                <h4 className="text-sm font-semibold mb-1">Failure categories</h4>
                {vlm
                  ? <p className="muted text-sm">The OCR-free VLM has no OCR stage, so the stage-attributed failure categories don't apply.</p>
                  : <table><tbody>{Object.entries(cat).sort((a, b) => b[1] - a[1]).map(([c, n]) => <tr key={c}><td>{c}</td><td className="text-right">{n}</td></tr>)}</tbody></table>}
              </div>
            </div>
          </div>
        )
      })}
    </>
  )
}

export default function EvaluatePage() {
  const [sp, setSp] = useSearchParams()
  const ds = sp.get('ds') ?? 'SROIE'
  const eng = sp.get('eng') ?? 'paddleocr'
  const setDs = (v: string) => { const n = new URLSearchParams(sp); n.set('ds', v); setSp(n) }
  const meta = useApi<{ models: string[]; datasets: string[]; vlm: string }>('/meta').data

  const [mode, setMode] = useState<'builtin' | 'upload'>('builtin')
  const [model, setModel] = useState('qwen2.5-3b')
  const [locale, setLocale] = useState('my')
  const fileRef = useRef<HTMLInputElement>(null)

  const isVlm = model === meta?.vlm
  const modelOpts = meta ? [...meta.models, meta.vlm] : []
  const modelLabel = (m: string) => (m === meta?.vlm ? 'Qwen2.5-VL-3B (OCR-free)' : m)
  const builtin = useJob<EvalResult>('/evaluate')
  const upload = useJob<EvalResult>('/evaluate-upload')
  const job = mode === 'builtin' ? builtin : upload
  const running = job.status === 'running'

  const runUpload = () => {
    const f = fileRef.current?.files?.[0]
    if (!f) return
    const fd = new FormData()
    fd.append('file', f); fd.append('engine', eng); fd.append('model', model); fd.append('locale', locale)
    upload.run(fd)
  }

  return (
    <div>
      <h1 className="text-2xl font-bold">Evaluate</h1>
      <p className="muted mt-1">Score a built-in subset, or upload your own labelled receipts, with accuracy + failure-taxonomy counts.</p>

      <div className="flex gap-2 mt-4">
        {(['builtin', 'upload'] as const).map((m) => (
          <button key={m} className={'chip' + (mode === m ? ' on' : '')} onClick={() => setMode(m)}>
            {m === 'builtin' ? 'Built-in subset' : 'Upload your own ZIP'}
          </button>
        ))}
      </div>

      {mode === 'builtin' ? (
        <div className="card p-4 mt-3 flex flex-wrap gap-3 items-end">
          <label className="text-sm">Dataset<br />
            <select className="chip mt-1" value={ds} onChange={(e) => setDs(e.target.value)}>
              {(meta?.datasets ?? ['SROIE', 'CORD']).map((d) => <option key={d} value={d}>{d}</option>)}
            </select>
          </label>
          <span className="text-sm muted mb-1.5">engine <b style={{ color: 'var(--text)' }}>{eng === 'paddleocr' ? 'PaddleOCR' : 'Tesseract'}</b></span>
          <label className="text-sm">Model<br />
            <select className="chip mt-1" value={model} onChange={(e) => setModel(e.target.value)}>
              {modelOpts.map((m) => <option key={m} value={m}>{modelLabel(m)}</option>)}
            </select>
          </label>
          <button className="chip on" disabled={running} onClick={() => builtin.run({ dataset: ds, engine: eng, model })}>
            {running ? 'Running…' : 'Run subset'}
          </button>
          <span className="muted text-sm mb-1.5">est. {estimate(model, 50)}</span>
        </div>
      ) : (
        <div className="card p-4 mt-3">
          <p className="text-sm mb-2">Upload a <b>.zip</b> containing your receipt images (.png/.jpg) and one labels file:</p>
          <pre className="text-xs p-3 rounded-lg mb-3" style={{ background: '#0F172A' }}>{`your.zip
├── receipt1.jpg
├── receipt2.jpg
└── labels.csv        (or labels.jsonl)

labels.csv columns:  id, company, date, address, total
  id matches the image filename (with or without extension);
  leave a field blank if it is not on the receipt.`}</pre>
          <div className="flex flex-wrap gap-3 items-end">
            <input ref={fileRef} type="file" accept=".zip" className="text-sm" />
            <label className="text-sm">Currency (total)<br />
              <select className="chip mt-1" value={locale} onChange={(e) => setLocale(e.target.value)}>
                <option value="my">Malaysian ringgit</option>
                <option value="id">Indonesian rupiah</option>
              </select>
            </label>
            <span className="text-sm muted mb-1.5">engine <b style={{ color: 'var(--text)' }}>{eng === 'paddleocr' ? 'PaddleOCR' : 'Tesseract'}</b></span>
            <label className="text-sm">Model<br />
              <select className="chip mt-1" value={model} onChange={(e) => setModel(e.target.value)}>
                {modelOpts.map((m) => <option key={m} value={m}>{modelLabel(m)}</option>)}
              </select>
            </label>
            <button className="chip on" disabled={running} onClick={runUpload}>{running ? 'Running…' : 'Evaluate upload'}</button>
            <span className="muted text-sm mb-1.5">est. {estimate(model)}</span>
          </div>
        </div>
      )}

      {running && <Progress progress={job.progress} />}
      {job.status === 'error' && <p className="mt-3" style={{ color: '#F87171' }}>{job.error}</p>}
      {job.status === 'done' && job.result && <Results r={job.result} vlm={isVlm} />}
    </div>
  )
}
