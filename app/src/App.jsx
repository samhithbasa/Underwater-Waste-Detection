import { useEffect, useRef, useState } from 'react'

const SERVER = 'https://abhisam-underwater-waste-detection.hf.space'
const MODELS = [
  { id: 'yolov9', name: 'YOLOv9' },
  { id: 'yolov10', name: 'YOLOv10' },
  { id: 'yolov11', name: 'YOLOv11' },
]
const SLOW_AFTER = 8000 // ms; the free server sleeps when nobody uses it

const percent = (n) => `${Math.round(n * 100)}%`
const label = (name) => name.replace('trash_', '').replaceAll('_', ' ')
const best = (result) => Math.max(...result.detections.map((d) => d.confidence))

const Icon = ({ d, size = 22 }) => (
  <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    <path d={d} />
  </svg>
)
const ICONS = {
  photo: 'M4 5h16a1.5 1.5 0 0 1 1.5 1.5v11A1.5 1.5 0 0 1 20 19H4a1.5 1.5 0 0 1-1.5-1.5v-11A1.5 1.5 0 0 1 4 5zM3 16l5-5 4.5 4.5L16 12l5 5M15.5 8.7v.01',
  server: 'M4 7h9M17 7h3M4 17h3M11 17h9M15 5v4M9 15v4',
  close: 'M6 6l12 12M18 6L6 18',
}

function App() {
  const [file, setFile] = useState(null)
  const [photo, setPhoto] = useState(null)
  const [model, setModel] = useState('yolov11')
  const [results, setResults] = useState({}) // by model, for this photo
  const [loading, setLoading] = useState(false)
  const [slow, setSlow] = useState(false)
  const [error, setError] = useState(null)
  const [server, setServer] = useState(SERVER)
  const picker = useRef(null)
  const sheet = useRef(null)

  const result = results[model]
  const at = MODELS.findIndex((m) => m.id === model)
  const tried = MODELS.filter((m) => results[m.id])

  useEffect(() => () => URL.revokeObjectURL(photo), [photo])

  const choose = (next) => {
    if (loading || !next?.type.startsWith('image/')) return
    setFile(next)
    setPhoto(URL.createObjectURL(next))
    setResults({})
    setError(null)
  }

  const detect = async () => {
    setLoading(true)
    setError(null)
    const timer = setTimeout(() => setSlow(true), SLOW_AFTER)
    const body = new FormData()
    body.append('image', file)
    body.append('version', model)
    try {
      const response = await fetch(`${server.trim().replace(/\/+$/, '')}/predict`, {
        method: 'POST',
        headers: { 'Bypass-Tunnel-Reminder': 'true' },
        body,
      })
      const data = await response.json().catch(() => ({}))
      if (!response.ok || !data.detections) throw new Error(data.error || `The server answered with an error (${response.status}).`)
      setResults((all) => ({ ...all, [model]: data }))
    } catch (err) {
      setError(err instanceof TypeError ? "Can't reach the server. Check your internet and the server address, then try again." : err.message)
    } finally {
      clearTimeout(timer)
      setSlow(false)
      setLoading(false)
    }
  }

  return (
    <div className="app">
      <header className="top">
        <img src="/logo.png" alt="" width="52" height="52" />
        <h1>Underwater Waste Vision</h1>
        <button type="button" className="knob" aria-label="Server settings" onClick={() => sheet.current.showModal()}>
          <Icon d={ICONS.server} />
        </button>
      </header>

      <main>
        <section className="card" onDragOver={(e) => e.preventDefault()} onDrop={(e) => { e.preventDefault(); choose(e.dataTransfer.files[0]) }}>
          {photo ? (
            <div className={`photo${loading ? ' is-looking' : ''}`}>
              <img src={photo} alt="Your underwater photo" />
              {result?.detections.map((d, i) => {
                const { width, height } = result.image_size
                const [x1, y1, x2, y2] = d.bbox
                return (
                  <span
                    key={`${model}${i}`}
                    className={`box${y1 / height < 0.1 ? ' is-low' : ''}`}
                    style={{ left: `${(x1 / width) * 100}%`, top: `${(y1 / height) * 100}%`, width: `${((x2 - x1) / width) * 100}%`, height: `${((y2 - y1) / height) * 100}%` }}
                  >
                    <b>{percent(d.confidence)}</b>
                  </span>
                )
              })}
            </div>
          ) : (
            <button type="button" className="empty" onClick={() => picker.current.click()}>
              <span className="empty-icon"><Icon d={ICONS.photo} size={34} /></span>
              <strong>Choose an underwater photo</strong>
              <span>Three AI models look for the waste</span>
            </button>
          )}
          <input ref={picker} type="file" accept="image/*" hidden onChange={(e) => { choose(e.target.files[0]); e.target.value = '' }} />

          <div className="models" role="group" aria-label="Model" style={{ '--at': at }}>
            {MODELS.map((m) => (
              <button key={m.id} type="button" aria-pressed={m.id === model} disabled={loading} onClick={() => { setModel(m.id); setError(null) }}>
                {m.name}
              </button>
            ))}
          </div>

          {!result && (
            <button type="button" className="gold" disabled={loading} onClick={photo ? detect : () => picker.current.click()}>
              {loading && <i className="spin" />}
              {loading ? 'Looking for waste' : photo ? 'Detect waste' : 'Choose photo'}
            </button>
          )}
          {photo && (
            <button type="button" className="plain" disabled={loading} onClick={() => picker.current.click()}>
              Choose another photo
            </button>
          )}
          <p className="note" role="status">{slow && 'The server was asleep. Waking it up can take a minute.'}</p>
          {error && <p className="error" role="alert">{error}</p>}
        </section>

        {result && (
          <section className="card" aria-live="polite">
            <p className="kind">{MODELS[at].name}</p>
            <h2>{result.count === 0 ? 'Nothing found' : `${result.count} ${result.count === 1 ? 'item' : 'items'} found`}</h2>
            {result.count === 0 && <p className="soft">This model sees no waste here. Another one might.</p>}
            <ul className="items">
              {result.detections.map((d, i) => (
                <li key={i}>
                  <span>{label(d.class)}</span>
                  <span className="soft">{Math.round(d.dimensions.width)} × {Math.round(d.dimensions.height)} px</span>
                  <b>{percent(d.confidence)}</b>
                  <i className="bar" style={{ '--score': d.confidence }} />
                </li>
              ))}
            </ul>
            <p className="soft">Photo size: {result.image_size.width} × {result.image_size.height} px</p>
          </section>
        )}

        {tried.length > 1 && (
          <section className="card">
            <h2>Models compared</h2>
            <ul className="compare">
              {tried.map((m) => (
                <li key={m.id}>
                  <button type="button" aria-pressed={m.id === model} disabled={loading} onClick={() => setModel(m.id)}>
                    <span>{m.name}</span>
                    <b>{results[m.id].count ? percent(best(results[m.id])) : 'None'}</b>
                    <small>{results[m.id].count} {results[m.id].count === 1 ? 'item' : 'items'}</small>
                  </button>
                </li>
              ))}
            </ul>
            <p className="soft">Each score is how sure the model is of its best find. Look at the boxes too: a high score can still be wrong.</p>
          </section>
        )}
      </main>

      <footer>&copy; 2024 Underwater Waste Detection System, AI for Planet</footer>

      <dialog ref={sheet} className="sheet" aria-labelledby="sheet-title" onClick={(e) => e.target === sheet.current && sheet.current.close()}>
        <form method="dialog">
          <header>
            <h2 id="sheet-title">Server</h2>
            <button className="knob" aria-label="Close"><Icon d={ICONS.close} size={20} /></button>
          </header>
          <label htmlFor="server">Server address</label>
          <input id="server" type="url" value={server} onChange={(e) => setServer(e.target.value)} />
          <p className="soft">Change this only if you run your own copy of the server.</p>
          <button type="button" className="plain" onClick={() => setServer(SERVER)}>Use the original address</button>
        </form>
      </dialog>
    </div>
  )
}

export default App
