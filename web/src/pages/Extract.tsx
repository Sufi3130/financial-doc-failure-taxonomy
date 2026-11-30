import { useEffect, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { useApi, useJob, estimate } from '../api'
import ExtractResult, { type Payload } from '../components/ExtractResult'
import Progress from '../components/Progress'
import UploadImage from '../components/UploadImage'

interface Meta { models: string[]; prompts: string[]; prompt_texts: Record<string, string>; datasets: string[]; vlm: string }
interface Receipt { id: string; dataset: string; labels: boolean }

function AboutOptions({ texts }: { texts: Record<string, string> }) {
  return (
    <details className="card p-4 mt-3">
      <summary className="font-semibold cursor-pointer">What do the prompt and grammar options do?</summary>
      <div className="mt-3 flex flex-col gap-4 leading-relaxed" style={{ maxWidth: 820 }}>
        <div>
          <b>Prompt v1 (baseline).</b> <span className="muted">The minimal instruction: do the task, return the
          four keys, copy each value exactly, use <code>null</code> when a field is absent, add nothing else.</span>
          {texts.v1 && <pre className="text-xs p-3 mt-2 rounded-lg overflow-x-auto" style={{ background: '#0F172A' }}>{texts.v1}</pre>}
        </div>
        <div>
          <b>Prompt v2 (disambiguation).</b> <span className="muted">v1 plus taxonomy-derived rules: registered
          company (not a brand or the buyer), final grand total (not cash/subtotal), copy multi-line values in full,
          all-<code>null</code> rather than prose on a blank page. Situational, so v1 is the default.</span>
          {texts.v2 && <pre className="text-xs p-3 mt-2 rounded-lg overflow-x-auto" style={{ background: '#0F172A' }}>{texts.v2}</pre>}
        </div>
        <div>
          <b>Grammar constraint.</b> <span className="muted">Forces valid JSON structure (never malformed), but not
          content; off by default so you can still see malformed output; slower; can't stop a derailment.</span>
        </div>
        <div>
          <b>OCR-free VLM.</b> <span className="muted">Choosing the Qwen2.5-VL model skips OCR entirely — the model
          reads the receipt image directly. Good on messy layouts, slow on CPU, and it has no OCR stage to attribute
          failures to.</span>
        </div>
      </div>
    </details>
  )
}

export default function ExtractPage() {
  const [sp, setSp] = useSearchParams()
  const ds = sp.get('ds') ?? 'SROIE'
  const eng = sp.get('eng') ?? 'paddleocr'
  const setDs = (v: string) => { const n = new URLSearchParams(sp); n.set('ds', v); setSp(n) }
  const meta = useApi<Meta>('/meta').data
  const receipts = useApi<Receipt[]>(`/receipts?dataset=${ds}`).data ?? []

  const [source, setSource] = useState<'builtin' | 'upload'>('builtin')
  const [receipt, setReceipt] = useState('')
  const [uploaded, setUploaded] = useState<{ id: string; labels: boolean }>()
  const [model, setModel] = useState('qwen2.5-3b')
  const [prompt, setPrompt] = useState('v1')
  const [grammar, setGrammar] = useState(false)
  useEffect(() => { if (receipts.length && !receipts.find((r) => r.id === receipt)) setReceipt(receipts[0].id) }, [receipts, receipt])

  const isVlm = model === meta?.vlm
  const active = source === 'builtin' ? receipt : uploaded?.id
  const modelOpts = meta ? [...meta.models, meta.vlm] : []
  const modelLabel = (m: string) => (m === meta?.vlm ? 'Qwen2.5-VL-3B (OCR-free)' : m)

  const job = useJob<Payload>('/extract')
  const running = job.status === 'running'

  return (
    <div>
      <h1 className="text-2xl font-bold">Extract</h1>
      <p className="muted mt-1">Run one receipt through OCR → model → validated JSON (or the OCR-free VLM), and see where any field went wrong.</p>

      <div className="flex gap-2 mt-4">
        {(['builtin', 'upload'] as const).map((s) => (
          <button key={s} className={'chip' + (source === s ? ' on' : '')} onClick={() => setSource(s)}>
            {s === 'builtin' ? 'Built-in receipt' : 'Upload your own'}
          </button>
        ))}
      </div>

      {source === 'upload' && <UploadImage onUploaded={(id, labels) => setUploaded({ id, labels })} />}
      {source === 'upload' && uploaded && <p className="muted text-sm mt-2">Using uploaded image <code>{uploaded.id}</code>{uploaded.labels ? ' (with labels)' : ' (no labels — JSON only)'}.</p>}

      <div className="card p-4 mt-3 flex flex-wrap gap-3 items-end">
        {source === 'builtin' && <>
          <label className="text-sm">Dataset<br />
            <select className="chip mt-1" value={ds} onChange={(e) => setDs(e.target.value)}>
              {(meta?.datasets ?? ['SROIE', 'CORD']).map((d) => <option key={d} value={d}>{d}</option>)}
            </select>
          </label>
          <label className="text-sm">Receipt<br />
            <select className="chip mt-1" value={receipt} onChange={(e) => setReceipt(e.target.value)} style={{ minWidth: 170 }}>
              {receipts.map((r) => <option key={r.id} value={r.id}>{r.id}{r.labels ? '' : ' (no labels)'}</option>)}
            </select>
          </label>
        </>}
        <label className="text-sm">Model<br />
          <select className="chip mt-1" value={model} onChange={(e) => setModel(e.target.value)}>
            {modelOpts.map((m) => <option key={m} value={m}>{modelLabel(m)}</option>)}
          </select>
        </label>
        <label className="text-sm" style={{ opacity: isVlm ? 0.4 : 1 }}>Prompt<br />
          <select className="chip mt-1" value={prompt} disabled={isVlm} onChange={(e) => setPrompt(e.target.value)}>
            {meta?.prompts.map((p) => <option key={p} value={p}>{p}</option>)}
          </select>
        </label>
        <label className="text-sm flex items-center gap-2" style={{ opacity: isVlm ? 0.4 : 1 }}>
          <input type="checkbox" checked={grammar} disabled={isVlm} onChange={(e) => setGrammar(e.target.checked)} /> grammar
        </label>
        <button className="chip on" disabled={running || !active}
          onClick={() => job.run({ receipt_id: active, engine: eng, model, prompt, grammar })}>
          {running ? 'Running…' : 'Run'}
        </button>
        <span className="muted text-sm">{isVlm ? 'OCR-free (reads image)' : `OCR engine: ${eng === 'paddleocr' ? 'PaddleOCR' : 'Tesseract'}`} · est. {estimate(isVlm ? 'phi3' : model)}</span>
      </div>

      {meta?.prompt_texts && <AboutOptions texts={meta.prompt_texts} />}

      {running && <Progress progress={job.progress} />}
      {job.status === 'error' && <p className="mt-3" style={{ color: '#F87171' }}>{job.error}</p>}
      {job.status === 'done' && job.result && <div className="mt-4"><ExtractResult p={job.result} /></div>}
    </div>
  )
}
