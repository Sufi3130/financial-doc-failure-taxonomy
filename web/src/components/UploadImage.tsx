import { useRef, useState } from 'react'
import { apiPost } from '../api'

const LABELS = ['company', 'date', 'address', 'total'] as const

// Upload one receipt image (+ optional expected values) and hand back an id the
// Extract / Live-compare pages can run, same as a built-in receipt.
export default function UploadImage({ onUploaded }: { onUploaded: (id: string, labels: boolean) => void }) {
  const fileRef = useRef<HTMLInputElement>(null)
  const [gold, setGold] = useState<Record<string, string>>({})
  const [locale, setLocale] = useState('my')
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string>()

  const upload = async () => {
    const f = fileRef.current?.files?.[0]
    if (!f) { setErr('choose an image first'); return }
    setBusy(true); setErr(undefined)
    try {
      const fd = new FormData()
      fd.append('file', f); fd.append('locale', locale)
      for (const k of LABELS) fd.append(k, gold[k] ?? '')
      const r = await apiPost<{ id: string; labels: boolean }>('/upload-image', fd)
      onUploaded(r.id, r.labels)
    } catch (e) { setErr(String(e)) } finally { setBusy(false) }
  }

  return (
    <div className="card p-4 mt-3">
      <p className="text-sm mb-2">Upload your own receipt image (.png/.jpg). Fill the expected values if you want a per-field verdict — leave them blank to just see the extraction.</p>
      <div className="flex flex-wrap gap-3 items-end">
        <input ref={fileRef} type="file" accept=".png,.jpg,.jpeg" className="text-sm" />
        <label className="text-sm">Currency<br />
          <select className="chip mt-1" value={locale} onChange={(e) => setLocale(e.target.value)}>
            <option value="my">Malaysian ringgit</option>
            <option value="id">Indonesian rupiah</option>
          </select>
        </label>
        <button className="chip on" disabled={busy} onClick={upload}>{busy ? 'Uploading…' : 'Use this image'}</button>
      </div>
      <div className="flex flex-wrap gap-2 mt-2">
        {LABELS.map((k) => (
          <input key={k} className="chip" style={{ minWidth: 150 }} placeholder={`expected ${k}`}
            value={gold[k] ?? ''} onChange={(e) => setGold({ ...gold, [k]: e.target.value })} />
        ))}
      </div>
      {err && <p className="text-xs mt-2" style={{ color: '#F87171' }}>{err}</p>}
    </div>
  )
}
