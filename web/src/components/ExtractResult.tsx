export interface Payload {
  error?: { stage: string; type: string; message: string } | null
  ocr_free?: boolean
  ocr_text: string
  ocr_image: string
  raw_output?: string | null
  outcome: {
    strict_valid?: boolean; schema_valid?: boolean
    lenient?: Record<string, unknown> | null
    failures?: { type: string; field?: string }[]
  }
  score?: { fields: Record<string, { pred: unknown; gold: unknown; normalized: boolean }> } | null
  taxonomy: { field: string; primary: string; why: string }[]
}

function Badge({ p }: { p: Payload }) {
  const o = p.outcome
  const [text, color] = o.strict_valid
    ? ['Strictly valid JSON', '#34D399']
    : o.schema_valid ? ['Schema-valid (after repair)', '#FBBF24'] : ['Invalid / unusable', '#F87171']
  return <span className="pill" style={{ background: color + '22', color }}>{text}</span>
}

export default function ExtractResult({ p, title }: { p: Payload; title?: string }) {
  if (p.error) return (
    <div className="card p-4">
      {title && <h3 className="font-semibold mb-1">{title}</h3>}
      <p style={{ color: '#F87171' }}>Error ({p.error.stage}): {p.error.type}: {p.error.message}</p>
    </div>
  )
  const whyOf = Object.fromEntries(p.taxonomy.map((t) => [t.field, t.why]))
  const fields = p.score ? Object.entries(p.score.fields) : []
  return (
    <div className="card p-4">
      <div className="flex items-center justify-between mb-3">
        {title ? <h3 className="font-semibold">{title}</h3> : <span />}
        <Badge p={p} />
      </div>

      {p.ocr_free && (
        <div className="mb-2 p-2 rounded text-xs" style={{ background: 'rgba(192,132,252,0.15)', color: '#C084FC' }}>
          OCR-free: the vision-language model read the image directly — there is no OCR stage, so no boxes and no OCR-vs-model attribution.
        </div>
      )}
      <img src={p.ocr_image} alt="receipt" className="rounded-lg border w-full"
        style={{ borderColor: 'var(--border)', maxHeight: 360, objectFit: 'contain', background: '#000' }} />
      {!p.ocr_free && <p className="muted text-xs mt-1">OCR boxes coloured by confidence: green high, amber, red low.</p>}

      <h4 className="font-semibold mt-3 mb-1 text-sm">Extracted JSON</h4>
      <pre className="text-xs p-3 rounded-lg overflow-x-auto" style={{ background: '#0F172A' }}>
        {JSON.stringify(p.outcome.lenient ?? {}, null, 2)}
      </pre>

      {fields.length > 0 && (
        <>
          <h4 className="font-semibold mt-3 mb-1 text-sm">Per-field verdict</h4>
          <table>
            <thead><tr><th>Field</th><th></th><th>Predicted</th><th>Gold</th></tr></thead>
            <tbody>
              {fields.map(([f, v]) => (
                <tr key={f}>
                  <td className="font-medium">{f}</td>
                  <td style={{ color: v.normalized ? '#34D399' : '#F87171' }}>{v.normalized ? '✓' : '✗'}</td>
                  <td>{String(v.pred ?? '—')}</td>
                  <td className="muted">{String(v.gold ?? '—')}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {fields.some(([f, v]) => !v.normalized && whyOf[f]) && (
            <div className="mt-2 flex flex-col gap-1">
              {fields.filter(([f, v]) => !v.normalized && whyOf[f]).map(([f]) => (
                <p key={f} className="text-xs"><b>{f}:</b> <span className="muted">{whyOf[f]}</span></p>
              ))}
            </div>
          )}
        </>
      )}

      <details className="mt-3">
        <summary className="muted text-xs cursor-pointer">Raw model output & OCR text</summary>
        <pre className="text-xs p-2 mt-1 rounded overflow-x-auto" style={{ background: '#0F172A' }}>{p.raw_output ?? '(none)'}</pre>
        <pre className="text-xs p-2 mt-1 rounded overflow-x-auto muted" style={{ background: '#0F172A', maxHeight: 160 }}>{p.ocr_text}</pre>
      </details>
    </div>
  )
}
