import { useEffect, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { useApi, useJob, estimate } from '../api'
import ExtractResult, { type Payload } from '../components/ExtractResult'
import Progress from '../components/Progress'
import UploadImage from '../components/UploadImage'

interface Meta { models: string[]; prompts: string[]; datasets: string[]; vlm: string }
interface Receipt { id: string }

export default function LiveComparePage() {
  const [sp, setSp] = useSearchParams()
  const ds = sp.get('ds') ?? 'SROIE'
  const eng = sp.get('eng') ?? 'paddleocr'
  const setDs = (v: string) => { const n = new URLSearchParams(sp); n.set('ds', v); setSp(n) }
  const meta = useApi<Meta>('/meta').data
  const receipts = useApi<Receipt[]>(`/receipts?dataset=${ds}`).data ?? []

  const [source, setSource] = useState<'builtin' | 'upload'>('builtin')
  const [receipt, setReceipt] = useState('')
  const [uploaded, setUploaded] = useState<{ id: string }>()
  const [models, setModels] = useState<string[]>([])
  const [prompt, setPrompt] = useState('v1')
  useEffect(() => { if (receipts.length && !receipt) setReceipt(receipts[0].id) }, [receipts, receipt])
  useEffect(() => { if (meta && !models.length) setModels(meta.models) }, [meta, models])

  const active = source === 'builtin' ? receipt : uploaded?.id
  const modelOpts = meta ? [...meta.models, meta.vlm] : []
  const modelLabel = (m: string) => (m === meta?.vlm ? 'Qwen2.5-VL-3B (OCR-free)' : m)
  const hasVlm = !!meta && models.includes(meta.vlm)

  const job = useJob<Record<string, Payload>>('/compare-live')
  const running = job.status === 'running'
  const toggle = (m: string) => setModels((xs) => xs.includes(m) ? xs.filter((x) => x !== m) : [...xs, m])

  return (
    <div>
      <h1 className="text-2xl font-bold">Live model comparison</h1>
      <p className="muted mt-1">Run one receipt through several models at once. Tick the <b>OCR-free VLM</b> to see how reading the image directly differs from OCR + a text model.</p>

      <div className="flex gap-2 mt-4">
        {(['builtin', 'upload'] as const).map((s) => (
          <button key={s} className={'chip' + (source === s ? ' on' : '')} onClick={() => setSource(s)}>
            {s === 'builtin' ? 'Built-in receipt' : 'Upload your own'}
          </button>
        ))}
      </div>

      {source === 'upload' && <UploadImage onUploaded={(id) => setUploaded({ id })} />}
      {source === 'upload' && uploaded && <p className="muted text-sm mt-2">Using uploaded image <code>{uploaded.id}</code>.</p>}

      <div className="card p-4 mt-3 flex flex-wrap gap-4 items-end">
        {source === 'builtin' && <>
          <label className="text-sm">Dataset<br />
            <select className="chip mt-1" value={ds} onChange={(e) => setDs(e.target.value)}>
              {(meta?.datasets ?? ['SROIE', 'CORD']).map((d) => <option key={d} value={d}>{d}</option>)}
            </select>
          </label>
          <label className="text-sm">Receipt<br />
            <select className="chip mt-1" value={receipt} onChange={(e) => setReceipt(e.target.value)} style={{ minWidth: 170 }}>
              {receipts.map((r) => <option key={r.id} value={r.id}>{r.id}</option>)}
            </select>
          </label>
        </>}
        <div className="text-sm">Models<br />
          <div className="flex flex-wrap gap-3 mt-1">
            {modelOpts.map((m) => (
              <label key={m} className="flex items-center gap-1"><input type="checkbox" checked={models.includes(m)} onChange={() => toggle(m)} />{modelLabel(m)}</label>
            ))}
          </div>
        </div>
        <label className="text-sm">Prompt<br />
          <select className="chip mt-1" value={prompt} onChange={(e) => setPrompt(e.target.value)}>
            {meta?.prompts.map((p) => <option key={p} value={p}>{p}</option>)}
          </select>
        </label>
        <button className="chip on" disabled={running || !active || !models.length}
          onClick={() => job.run({ receipt_id: active, models, engine: eng, prompt })}>
          {running ? 'Running…' : 'Run comparison'}
        </button>
        <span className="muted text-sm">est. {estimate(models[0] ?? 'qwen2.5-3b', models.length)}{hasVlm ? ' + the VLM is slow (~3–4 min)' : ''}</span>
      </div>

      {running && <Progress progress={job.progress} />}
      {job.status === 'error' && <p className="mt-3" style={{ color: '#F87171' }}>{job.error}</p>}
      {job.status === 'done' && job.result && (
        <div className="grid gap-3 mt-4" style={{ gridTemplateColumns: `repeat(${Math.min(Object.keys(job.result).length, 3)}, minmax(0, 1fr))` }}>
          {Object.entries(job.result).map(([m, p]) => <ExtractResult key={m} p={p} title={modelLabel(m)} />)}
        </div>
      )}
    </div>
  )
}
