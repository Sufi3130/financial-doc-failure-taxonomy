import { NavLink, Route, Routes, useSearchParams } from 'react-router-dom'
import Overview from './pages/Overview'
import Compare from './pages/Compare'
import Browse from './pages/Browse'
import Extract from './pages/Extract'
import LiveCompare from './pages/LiveCompare'
import Evaluate from './pages/Evaluate'

const PAGES = [
  { to: '/', label: 'Overview', end: true },
  { to: '/compare', label: 'Compare' },
  { to: '/browse', label: 'Browse' },
  { to: '/extract', label: 'Extract' },
  { to: '/live-compare', label: 'Live compare' },
  { to: '/evaluate', label: 'Evaluate' },
]
const DATASETS = ['SROIE', 'CORD']
const ENGINES: [string, string][] = [['paddleocr', 'PaddleOCR'], ['tesseract', 'Tesseract']]

// The dataset/engine selectors live in the URL (?ds=&eng=) so a page is shareable
// and a refresh keeps its place. Pages read them with useSearchParams.
function Selectors() {
  const [sp, setSp] = useSearchParams()
  const ds = sp.get('ds') ?? 'SROIE'
  const eng = sp.get('eng') ?? 'paddleocr'
  const set = (k: string, v: string) => { const n = new URLSearchParams(sp); n.set(k, v); setSp(n) }
  return (
    <div className="mt-4">
      <div className="muted text-xs font-bold tracking-wide mb-1">DATASET</div>
      <div className="flex gap-2 mb-3">
        {DATASETS.map((d) => (
          <button key={d} className={'chip' + (ds === d ? ' on' : '')} onClick={() => set('ds', d)}>{d}</button>
        ))}
      </div>
      <div className="muted text-xs font-bold tracking-wide mb-1">OCR ENGINE</div>
      <div className="flex gap-2">
        {ENGINES.map(([v, label]) => (
          <button key={v} className={'chip' + (eng === v ? ' on' : '')} onClick={() => set('eng', v)}>{label}</button>
        ))}
      </div>
    </div>
  )
}

export default function App() {
  const [sp] = useSearchParams()
  const qs = sp.toString() ? '?' + sp.toString() : ''
  return (
    <div className="flex min-h-screen">
      <aside className="w-60 shrink-0 p-4 border-r" style={{ borderColor: 'var(--border)', background: 'var(--panel)' }}>
        <div className="flex items-center gap-2 font-bold mb-4">
          <span className="grid place-items-center w-7 h-7 rounded-md text-white font-bold"
            style={{ background: 'var(--accent)' }}>F</span>
          Failure Taxonomy
        </div>
        <span className="pill" style={{ background: 'var(--accent-soft)', color: 'var(--accent)' }}>● Runs locally</span>
        <nav className="mt-4 flex flex-col gap-1">
          {PAGES.map((p) => (
            <NavLink key={p.to} to={p.to + qs} end={p.end}
              className={({ isActive }) => 'nav' + (isActive ? ' on' : '')}>{p.label}</NavLink>
          ))}
        </nav>
        <Selectors />
        <p className="muted text-xs mt-6 leading-relaxed">
          BSc thesis · ELTE · local, GDPR-compliant pipeline. Models run on CPU.
        </p>
      </aside>
      <main className="flex-1 p-8 max-w-[1200px]">
        <Routes>
          <Route path="/" element={<Overview />} />
          <Route path="/compare" element={<Compare />} />
          <Route path="/browse" element={<Browse />} />
          <Route path="/extract" element={<Extract />} />
          <Route path="/live-compare" element={<LiveCompare />} />
          <Route path="/evaluate" element={<Evaluate />} />
        </Routes>
      </main>
    </div>
  )
}
