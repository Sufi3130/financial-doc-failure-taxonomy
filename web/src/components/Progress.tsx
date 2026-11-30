// A live progress bar. The backend reports progress as "k/n" (receipts) for
// batch jobs, or a stage name ("warming up"/"ocr"/"llm"/"parse"/"scoring") for
// single runs; both map to a width here. The CSS transition makes each step glide.
const STAGE: Record<string, number> = { 'warming up': 6, ocr: 15, llm: 60, parse: 90, scoring: 97 }

export default function Progress({ progress }: { progress?: string }) {
  let pct = 8
  let label = progress ?? 'starting…'
  const m = progress?.match(/^(\d+)\/(\d+)$/)
  if (m) { pct = (100 * +m[1]) / +m[2]; label = `${m[1]} / ${m[2]} done` }
  else if (progress && progress in STAGE) { pct = STAGE[progress]; label = progress }
  return (
    <div className="mt-3" style={{ maxWidth: 520 }}>
      <div className="track" style={{ height: 12 }}>
        <div className="fill" style={{ width: `${pct}%`, background: 'var(--accent)', transition: 'width 0.5s ease' }} />
      </div>
      <div className="muted text-xs mt-1">{label} · first run loads the model (~1–2 min)</div>
    </div>
  )
}
