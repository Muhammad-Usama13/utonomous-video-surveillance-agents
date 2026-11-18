import { useEffect, useMemo, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import {
  CartesianGrid, Legend, Line, LineChart, ReferenceArea, ReferenceLine,
  ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts'
import { api } from '../utils/api'
import { Btn, EmptyState, Panel, SectionHeader, Spinner } from '../components/UI'
import { clsx } from 'clsx'

const MAIN_METHODS = [
  'MOG2 foreground ratio', 'Farneback Q75', 'Farneback P99', 'Linear fusion (v1)',
  'AVSA motion-only', 'AVSA', 'AVSA motion-only (train-calibrated)', 'AVSA (train-calibrated)',
]
const ABLATIONS = [
  'w/o OC-EKD', 'w/o MoL reliability', 'w/o spatial-peer z', 'w/o median-MAD',
  'w/o directional entropy', 'w/o semantic prior', 'w/o Noisy-OR (linear)', 'AVSA-core (no OC-EKD, no MoL)',
]
const PERSISTENCE = ['K=1', 'K=3', 'AVSA', 'K=8']
const ROC_COLORS = {
  'AVSA': '#2563eb', 'AVSA motion-only': '#0891b2', 'Farneback P99': '#d97706',
  'MOG2 foreground ratio': '#64748b', 'Linear fusion (v1)': '#dc2626',
}

const pct = v => (v === null || v === undefined || Number.isNaN(v) ? '–' : `${(v * 100).toFixed(1)}`)
const num = (v, d = 2) => (v === null || v === undefined ? '–' : Number(v).toFixed(d))

function Th({ children, right }) {
  return (
    <th className={clsx('px-3 py-2 text-[10px] font-mono uppercase tracking-wider text-[var(--text-muted)] font-semibold whitespace-nowrap', right ? 'text-right' : 'text-left')}>
      {children}
    </th>
  )
}
function Td({ children, right, bold, className }) {
  return (
    <td className={clsx('px-3 py-2 text-xs whitespace-nowrap', right && 'text-right font-mono tabular-nums', bold && 'font-bold text-[var(--text-primary)]', className)}>
      {children}
    </td>
  )
}
function Table({ head, children }) {
  return (
    <div className="overflow-x-auto rounded-lg border border-[var(--border)]">
      <table className="w-full border-collapse">
        <thead className="bg-[var(--bg-surface)]"><tr>{head}</tr></thead>
        <tbody className="divide-y divide-[var(--border)]">{children}</tbody>
      </table>
    </div>
  )
}
function Note({ children }) {
  return <p className="mt-3 text-[11px] leading-relaxed text-[var(--text-muted)]">{children}</p>
}

export default function Benchmarks() {
  const navigate = useNavigate()
  const [data, setData] = useState(null)
  const [error, setError] = useState('')
  const [dsKey, setDsKey] = useState(null)

  useEffect(() => {
    api.getBenchmarks()
      .then(d => { setData(d); setDsKey(Object.keys(d.datasets)[0] || null) })
      .catch(e => setError(e.message))
  }, [])

  if (error) return <div className="p-8"><EmptyState icon="⚠️" title="Could not load benchmark results" sub={error} /></div>
  if (!data) return <div className="flex h-full items-center justify-center"><Spinner size={28} /></div>
  if (!dsKey) {
    return (
      <div className="p-8">
        <EmptyState
          icon="📊" title="No benchmark results yet"
          sub="Run `python scripts/run_benchmarks.py` in backend/ to produce them. This page only displays numbers found in backend/results/."
        />
      </div>
    )
  }

  const ds = data.datasets[dsKey].k1
  const k3 = data.datasets[dsKey].k3

  return (
    <div className="flex h-full flex-col gap-6 overflow-y-auto p-6 lg:p-8">
      <div>
        <h1 className="text-2xl font-extrabold tracking-tight text-[var(--text-primary)]">Benchmarks</h1>
        <p className="mt-1 max-w-3xl text-xs text-[var(--text-muted)]">
          Every number on this page is read from the result files written by the benchmark scripts, or recomputed on
          request. Nothing is typed in by hand. Pick a dataset, inspect any test clip frame by frame, and re-run the
          models yourself to check the published scores.
        </p>
      </div>

      <div className="flex flex-wrap gap-2">
        {Object.entries(data.datasets).map(([key, v]) => (
          <button
            key={key}
            onClick={() => setDsKey(key)}
            className={clsx(
              'rounded-lg border px-4 py-2 text-xs font-semibold transition-all',
              key === dsKey
                ? 'border-[var(--accent)] bg-[var(--accent-light)] text-[var(--accent)]'
                : 'border-[var(--border)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
            )}
          >
            {v.k1.title}
          </button>
        ))}
      </div>

      <DatasetSummary ds={ds} />
      <MainResults ds={ds} k3={k3} />
      <div className="grid gap-6 xl:grid-cols-2">
        <RocPanel ds={ds} />
        <AblationPanel ds={ds} />
      </div>
      <EventPanel ds={ds} deployed={data.deployed_settings} />
      <ClipExplorer key={dsKey} dsKey={dsKey} ds={ds} available={data.data_available[dsKey]} navigate={navigate} />
      <VerifyPanel key={`v-${dsKey}`} dsKey={dsKey} />
      <RobustnessPanel robustness={data.robustness} datasets={data.datasets} />
      <ReportAuditPanel audit={data.report_audit} />
    </div>
  )
}

function DatasetSummary({ ds }) {
  const lat = ds.latency_ms || {}
  const items = [
    ['Test clips', ds.n_clips],
    ['Test frames', ds.n_frames.toLocaleString()],
    ['Anomalous frames', `${pct(ds.anomalous_fraction)}%`],
    ['Resolution', ds.resolution],
    ['Per-frame latency', lat.total_mean ? `${num(lat.total_mean, 1)} ms` : '–'],
    ['Throughput', lat.frames_per_second ? `${num(lat.frames_per_second, 1)} frames/s` : '–'],
  ]
  return (
    <Panel>
      <div className="grid grid-cols-2 gap-4 md:grid-cols-3 xl:grid-cols-6">
        {items.map(([label, value]) => (
          <div key={label}>
            <p className="text-[10px] font-mono uppercase tracking-wider text-[var(--text-muted)]">{label}</p>
            <p className="mt-1 text-lg font-bold text-[var(--text-primary)]">{value}</p>
          </div>
        ))}
      </div>
      <Note>
        Run {new Date(ds.generated_at).toLocaleString()} on {ds.environment.gpu} (PyTorch {ds.environment.torch}).
        Latency is detector {num(lat.vision_ms?.mean, 1)} ms + optical flow {num(lat.flow_ms?.mean, 1)} ms + scoring{' '}
        {num(lat.postproc_ms?.mean, 1)} ms on the real test frames, every frame processed; video decoding and drawing are excluded.
      </Note>
    </Panel>
  )
}

function MainResults({ ds, k3 }) {
  const rows = MAIN_METHODS.filter(m => ds.methods[m])
  const best = Math.max(...rows.map(m => ds.methods[m].micro_auroc))
  const hasPixel = rows.some(m => ds.methods[m].pixel)
  return (
    <Panel>
      <SectionHeader icon="📈" title="Frame-level detection" sub={`${ds.title} · all ${ds.n_frames.toLocaleString()} test frames · official ground truth`} />
      <Table head={<>
        <Th>Method</Th><Th right>AUROC %</Th><Th right>95% CI</Th><Th right>Macro AUROC %</Th><Th right>AP %</Th><Th right>EER %</Th>
        {hasPixel && <><Th right>Pixel AUROC %</Th><Th right>Pixel AP %</Th></>}
        {k3 && <Th right>AUROC % (every 3rd frame)</Th>}
      </>}>
        {rows.map(m => {
          const r = ds.methods[m]
          return (
            <tr key={m} className={m === 'AVSA' ? 'bg-[var(--accent-light)]' : ''}>
              <Td bold={m === 'AVSA'}>{m}</Td>
              <Td right bold={r.micro_auroc === best}>{pct(r.micro_auroc)}</Td>
              <Td right>{pct(r.micro_auroc_ci95[0])}–{pct(r.micro_auroc_ci95[1])}</Td>
              <Td right>{pct(r.macro_auroc)}</Td>
              <Td right>{pct(r.average_precision)}</Td>
              <Td right>{pct(r.eer)}</Td>
              {hasPixel && <><Td right>{pct(r.pixel?.pixel_auroc)}</Td><Td right>{pct(r.pixel?.pixel_ap)}</Td></>}
              {k3 && <Td right>{pct(k3.methods[m]?.micro_auroc)}</Td>}
            </tr>
          )
        })}
      </Table>
      <Note>
        AUROC is computed over all test frames concatenated; the confidence interval resamples whole clips. Macro AUROC
        averages the {ds.methods['AVSA']?.macro_clips} clips that contain both normal and anomalous frames. A random
        scorer has an AP equal to the anomalous-frame share ({pct(ds.anomalous_fraction)}%).
        {hasPixel && ` Pixel scores compare the anomaly map with the official masks on the ${ds.n_clips_with_pixel_gt} clips that have them; they are per-pixel statistics, not the 40%-overlap criterion used in older papers.`}
        {' '}“Train-calibrated” rows take their motion baseline from the official training split; all other rows use only the first 20 frames of each test clip.
      </Note>
    </Panel>
  )
}

function RocPanel({ ds }) {
  const methods = Object.keys(ROC_COLORS).filter(m => ds.methods[m])
  return (
    <Panel>
      <SectionHeader icon="📉" title="ROC curves" sub="True-positive rate against false-positive rate" />
      <div className="h-72">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart margin={{ top: 5, right: 10, bottom: 15, left: 0 }}>
            <CartesianGrid stroke="var(--border)" strokeDasharray="3 3" />
            <XAxis type="number" dataKey="fpr" domain={[0, 1]} tick={{ fontSize: 10 }} label={{ value: 'False-positive rate', position: 'insideBottom', offset: -8, fontSize: 10 }} />
            <YAxis type="number" domain={[0, 1]} tick={{ fontSize: 10 }} />
            <Tooltip formatter={v => Number(v).toFixed(3)} labelFormatter={v => `FPR ${Number(v).toFixed(3)}`} />
            <Legend verticalAlign="top" wrapperStyle={{ fontSize: 10 }} />
            <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="var(--text-muted)" strokeDasharray="4 4" />
            {methods.map(m => (
              <Line
                key={m} name={m} dataKey="tpr" type="linear" dot={false} strokeWidth={m === 'AVSA' ? 2.5 : 1.5}
                stroke={ROC_COLORS[m]} isAnimationActive={false}
                data={ds.methods[m].roc.fpr.map((f, i) => ({ fpr: f, tpr: ds.methods[m].roc.tpr[i] }))}
              />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </Panel>
  )
}

function AblationPanel({ ds }) {
  const ref = ds.methods['AVSA']
  const rows = ABLATIONS.filter(m => ds.methods[m])
  if (!ref || !rows.length) return null
  return (
    <Panel>
      <SectionHeader icon="🧪" title="Ablation" sub="Each row removes one component from the deployed configuration" />
      <Table head={<><Th>Variant</Th><Th right>AUROC %</Th><Th right>Change</Th><Th right>Pixel AP %</Th></>}>
        <tr className="bg-[var(--accent-light)]">
          <Td bold>AVSA (deployed)</Td><Td right bold>{pct(ref.micro_auroc)}</Td><Td right>–</Td><Td right>{pct(ref.pixel?.pixel_ap)}</Td>
        </tr>
        {rows.map(m => {
          const r = ds.methods[m]
          const d = (r.micro_auroc - ref.micro_auroc) * 100
          return (
            <tr key={m}>
              <Td>{m}</Td>
              <Td right>{pct(r.micro_auroc)}</Td>
              <Td right className={d > 0.05 ? 'text-[var(--success)]' : d < -0.05 ? 'text-[var(--danger)]' : ''}>
                {d > 0 ? '+' : ''}{d.toFixed(1)}
              </Td>
              <Td right>{pct(r.pixel?.pixel_ap)}</Td>
            </tr>
          )
        })}
      </Table>
      <Note>
        A negative change means the component helps on this dataset; a positive change (green) means the system scores
        higher without it. Changes smaller than the confidence interval in the table above are not meaningful.
      </Note>
    </Panel>
  )
}

function EventPanel({ ds, deployed }) {
  const rows = PERSISTENCE.filter(m => ds.methods[m]?.events)
  if (!rows.length) return null
  return (
    <Panel>
      <SectionHeader icon="🔔" title="Alerts an operator would receive" sub="Event-level behaviour at the deployed thresholds" />
      <Table head={<>
        <Th>Persistence</Th><Th right>Events detected</Th><Th right>Event recall %</Th><Th right>Alerts raised</Th>
        <Th right>False alerts</Th><Th right>False alerts / 1,000 normal frames</Th><Th right>Median delay (frames)</Th>
      </>}>
        {rows.map(m => {
          const e = ds.methods[m].events
          const label = m === 'AVSA' ? `K=${deployed.sustain_frames} (deployed)` : m
          return (
            <tr key={m} className={m === 'AVSA' ? 'bg-[var(--accent-light)]' : ''}>
              <Td bold={m === 'AVSA'}>{label}</Td>
              <Td right>{e.events_detected} / {e.n_events}</Td>
              <Td right>{pct(e.event_recall)}</Td>
              <Td right>{e.n_alerts}</Td>
              <Td right>{e.false_alerts}</Td>
              <Td right>{num(e.false_alerts_per_1k_normal_frames, 1)}</Td>
              <Td right>{e.median_delay_frames ?? '–'}</Td>
            </tr>
          )
        })}
      </Table>
      <Note>
        An event is one uninterrupted run of anomalous frames in the ground truth. It counts as detected when at least
        one alert fires inside it. An alert on a frame labelled normal is a false alert. K is the number of consecutive
        frames a condition must hold before an alert is raised.
      </Note>
    </Panel>
  )
}

function ClipExplorer({ dsKey, ds, available, navigate }) {
  const clips = Object.keys(ds.methods['AVSA']?.per_clip || {})
  const [clip, setClip] = useState(clips[0])
  const [method, setMethod] = useState('AVSA')
  const [clipData, setClipData] = useState(null)
  const [job, setJob] = useState(null)
  const [busy, setBusy] = useState('')
  const [msg, setMsg] = useState('')
  const timer = useRef(null)

  useEffect(() => {
    setClipData(null); setJob(null); setMsg('')
    if (clip) api.getBenchmarkClip(dsKey, clip).then(setClipData).catch(e => setMsg(e.message))
    return () => clearInterval(timer.current)
  }, [dsKey, clip])

  const chart = useMemo(() => {
    if (!clipData) return []
    const sc = clipData.methods[method]?.scores || []
    const max = Math.max(...sc, 1e-9)
    const rerun = job?.result?.rerun_scores
    return sc.map((s, i) => ({
      frame: i,
      score: method === 'AVSA' || method.startsWith('AVSA') || method.startsWith('w/o') || method.startsWith('K=') ? s : s / max,
      rerun: rerun && method === 'AVSA' ? rerun[i] : undefined,
    }))
  }, [clipData, method, job])

  async function rerun() {
    setMsg(''); setBusy('rerun')
    try {
      const j = await api.rerunBenchmarkClip(dsKey, clip)
      setJob(j)
      timer.current = setInterval(async () => {
        const s = await api.getBenchmarkJob(j.job_id)
        setJob(s)
        if (s.status !== 'running') { clearInterval(timer.current); setBusy('') }
      }, 1500)
    } catch (e) { setMsg(e.message); setBusy('') }
  }

  async function openLive() {
    setMsg(''); setBusy('live')
    try {
      const res = await api.openBenchmarkClipLive(dsKey, clip)
      navigate(`/sessions/${res.session_id}`)
    } catch (e) { setMsg(e.message); setBusy('') }
  }

  const info = ds.methods[method]?.per_clip?.[clip]
  const methodOptions = Object.keys(ds.methods)

  return (
    <Panel>
      <SectionHeader icon="🎞️" title="Clip explorer" sub="Per-frame score against the official ground truth" />
      <div className="flex flex-wrap items-end gap-3">
        <label className="text-[10px] font-mono uppercase tracking-wider text-[var(--text-muted)]">
          Clip
          <select value={clip} onChange={e => setClip(e.target.value)} className="mt-1 block rounded-lg border border-[var(--border)] bg-[var(--bg-surface)] px-3 py-2 text-xs text-[var(--text-primary)]">
            {clips.map(c => <option key={c} value={c}>{c}</option>)}
          </select>
        </label>
        <label className="text-[10px] font-mono uppercase tracking-wider text-[var(--text-muted)]">
          Method
          <select value={method} onChange={e => setMethod(e.target.value)} className="mt-1 block rounded-lg border border-[var(--border)] bg-[var(--bg-surface)] px-3 py-2 text-xs text-[var(--text-primary)]">
            {methodOptions.map(m => <option key={m} value={m}>{m}</option>)}
          </select>
        </label>
        <div className="ml-auto flex gap-2">
          <Btn variant="secondary" onClick={rerun} disabled={!available || !!busy} icon={busy === 'rerun' ? <Spinner size={12} /> : '🔁'}>
            Re-run models on this clip
          </Btn>
          <Btn onClick={openLive} disabled={!available || !!busy} icon={busy === 'live' ? <Spinner size={12} /> : '▶'}>
            Open in live player
          </Btn>
        </div>
      </div>

      {!available && <Note>The dataset files are not on this machine, so re-running is disabled. Stored scores are still shown. Run scripts/download_datasets.sh to enable it.</Note>}
      {msg && <p className="mt-3 text-xs text-[var(--danger)]">{msg}</p>}

      <div className="mt-4 h-64">
        {!clipData ? <div className="flex h-full items-center justify-center"><Spinner /></div> : (
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={chart} margin={{ top: 5, right: 10, bottom: 15, left: 0 }}>
              <CartesianGrid stroke="var(--border)" strokeDasharray="3 3" />
              <XAxis dataKey="frame" tick={{ fontSize: 10 }} label={{ value: 'Frame', position: 'insideBottom', offset: -8, fontSize: 10 }} />
              <YAxis domain={[0, 1]} tick={{ fontSize: 10 }} />
              <Tooltip formatter={v => Number(v).toFixed(3)} labelFormatter={v => `Frame ${v}`} />
              <Legend verticalAlign="top" wrapperStyle={{ fontSize: 10 }} />
              {clipData.events.map(([s, e]) => (
                <ReferenceArea key={s} x1={s} x2={e} fill="var(--danger)" fillOpacity={0.12} stroke="none" />
              ))}
              <Line name={`${method} score (published)`} dataKey="score" dot={false} stroke="#2563eb" strokeWidth={1.8} isAnimationActive={false} />
              {job?.result && method === 'AVSA' && (
                <Line name="Score from this re-run" dataKey="rerun" dot={false} stroke="#16a34a" strokeDasharray="5 3" strokeWidth={1.5} isAnimationActive={false} />
              )}
            </LineChart>
          </ResponsiveContainer>
        )}
      </div>
      <Note>
        Shaded bands are the frames the dataset authors labelled anomalous. {info && `This clip has ${info.frames} frames, ${info.anomalous_frames} anomalous; `}
        {info && (info.auroc === null ? 'it contains only one class, so a per-clip AUROC is undefined.' : `${method} reaches ${pct(info.auroc)}% AUROC on it.`)}
        {' '}Baseline scores are rescaled to 0–1 for display only.
      </Note>

      {job && (
        <div className="mt-4 rounded-lg border border-[var(--border)] bg-[var(--bg-surface)] p-4 text-xs">
          {job.status === 'running' && <p>Running the detector and optical flow on {job.clip}… {Math.round(job.progress * 100)}%</p>}
          {job.status === 'error' && <p className="text-[var(--danger)]">Re-run failed: {job.error}</p>}
          {job.status === 'done' && (
            <p>
              <span className={clsx('font-bold', job.result.reproduced ? 'text-[var(--success)]' : 'text-[var(--danger)]')}>
                {job.result.reproduced ? 'Reproduced.' : 'Differs from the published scores.'}
              </span>{' '}
              Fresh run over {job.result.frames} frames: AUROC {pct(job.result.rerun_auroc)}% (published {pct(job.result.published_auroc)}%).
              Per-frame score difference: mean {job.result.mean_abs_score_difference}, largest {job.result.max_abs_score_difference}.
              A run counts as reproduced when the mean difference is under 0.01 and the AUROC is within one point; small differences come from half-precision GPU arithmetic.
            </p>
          )}
        </div>
      )}
    </Panel>
  )
}

function VerifyPanel({ dsKey }) {
  const [res, setRes] = useState(null)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')
  async function run() {
    setBusy(true); setErr('')
    try { setRes(await api.verifyBenchmark(dsKey)) } catch (e) { setErr(e.message) }
    setBusy(false)
  }
  return (
    <Panel>
      <SectionHeader
        icon="✅" title="Check the published metrics"
        sub="Recomputes AUROC and AP from the stored per-frame scores"
        action={<Btn variant="secondary" onClick={run} disabled={busy} icon={busy ? <Spinner size={12} /> : '🧮'}>Recompute now</Btn>}
      />
      {err && <p className="text-xs text-[var(--danger)]">{err}</p>}
      {res && (
        <>
          <p className={clsx('mb-3 text-xs font-semibold', res.all_match ? 'text-[var(--success)]' : 'text-[var(--danger)]')}>
            {res.all_match ? `All ${res.rows.length} methods match the published values.` : 'Some values do not match the published file.'}
            {' '}({res.frames.toLocaleString()} frames, {res.anomalous_frames.toLocaleString()} anomalous)
          </p>
          <Table head={<><Th>Method</Th><Th right>Published AUROC</Th><Th right>Recomputed</Th><Th right>Published AP</Th><Th right>Recomputed</Th><Th right>Match</Th></>}>
            {res.rows.map(r => (
              <tr key={r.method}>
                <Td>{r.method}</Td>
                <Td right>{r.published_auroc.toFixed(4)}</Td><Td right>{r.recomputed_auroc.toFixed(4)}</Td>
                <Td right>{r.published_ap.toFixed(4)}</Td><Td right>{r.recomputed_ap.toFixed(4)}</Td>
                <Td right className={r.match ? 'text-[var(--success)]' : 'text-[var(--danger)]'}>{r.match ? 'yes' : 'no'}</Td>
              </tr>
            ))}
          </Table>
        </>
      )}
      {!res && !err && <Note>This checks the arithmetic. To check the scores themselves, use “Re-run models on this clip” above.</Note>}
    </Panel>
  )
}

function RobustnessPanel({ robustness, datasets }) {
  const entries = Object.values(robustness || {})
  if (!entries.length) return null
  const methods = Object.keys(entries[0].methods)
  const dsKey = entries[0].dataset
  const clean = datasets[dsKey]?.k1
  const label = p => ({
    gaussian_noise_s10: 'Gaussian noise σ=10', gaussian_noise_s25: 'Gaussian noise σ=25',
    low_light_035: 'Brightness ×0.35', camera_jitter_3px: 'Camera jitter ±3 px',
  }[p] || p)
  return (
    <Panel>
      <SectionHeader icon="🌫️" title="Degraded images" sub={`Synthetic perturbations applied to every ${clean?.title || dsKey} test frame · AUROC %`} />
      <Table head={<><Th>Condition</Th>{methods.map(m => <Th key={m} right>{m}</Th>)}<Th right>Mean flow reliability</Th></>}>
        {clean && (
          <tr>
            <Td bold>Clean</Td>
            {methods.map(m => <Td key={m} right>{pct(clean.methods[m]?.micro_auroc)}</Td>)}
            <Td right>{num(clean.mean_flow_reliability, 4)}</Td>
          </tr>
        )}
        {entries.map(e => (
          <tr key={e.perturbation}>
            <Td>{label(e.perturbation)}</Td>
            {methods.map(m => <Td key={m} right>{pct(e.methods[m]?.micro_auroc)}</Td>)}
            <Td right>{num(e.mean_flow_reliability, 4)}</Td>
          </tr>
        ))}
      </Table>
      <Note>These are synthetic degradations of benchmark frames, not recordings from degraded cameras.</Note>
    </Panel>
  )
}

function ReportAuditPanel({ audit }) {
  const [reports, setReports] = useState(null)
  const [onlyFlagged, setOnlyFlagged] = useState(false)
  if (!audit) return null
  const v = audit.verifier
  const c = audit.independent_person_count_check
  const shown = (reports || []).filter(r => !onlyFlagged || !r.verifier_pass || r.independent_count_error)
  return (
    <Panel>
      <SectionHeader icon="📝" title="Incident reports and the rule-based verifier" sub={`${audit.reports_generated} reports written by ${audit.model} from real alert telemetry`} />
      <div className="grid gap-4 md:grid-cols-3">
        <div><p className="text-[10px] font-mono uppercase tracking-wider text-[var(--text-muted)]">Flagged by the verifier</p>
          <p className="mt-1 text-lg font-bold">{v.flagged} of {audit.reports_generated} ({pct(v.flag_rate)}%)</p></div>
        <div><p className="text-[10px] font-mono uppercase tracking-wider text-[var(--text-muted)]">Reports stating a wrong person count</p>
          <p className="mt-1 text-lg font-bold">{c.reports_with_wrong_count} of {c.reports_stating_a_count}</p></div>
        <div><p className="text-[10px] font-mono uppercase tracking-wider text-[var(--text-muted)]">…of which the verifier missed</p>
          <p className="mt-1 text-lg font-bold">{c.wrong_count_not_flagged_by_verifier}</p></div>
      </div>

      <h3 className="mb-2 mt-5 text-xs font-bold text-[var(--text-primary)]">Fault injection: which errors do the rules catch?</h3>
      <Table head={<><Th>Error inserted into an accepted report</Th><Th right>Reports altered</Th><Th right>Caught</Th><Th right>Detection %</Th></>}>
        {audit.fault_injection.map(f => (
          <tr key={f.fault}>
            <Td>{f.fault}</Td><Td right>{f.applied}</Td><Td right>{f.caught}</Td>
            <Td right className={f.detection_rate === 1 ? 'text-[var(--success)]' : f.detection_rate === 0 ? 'text-[var(--danger)]' : ''}>{pct(f.detection_rate)}</Td>
          </tr>
        ))}
      </Table>
      <Note>
        Fault injection shows which kinds of error the four rules cover. It does not say how often a language model
        makes such errors; the first row of figures above does that for this sample.
      </Note>

      <div className="mt-4 flex items-center gap-3">
        {!reports
          ? <Btn variant="secondary" onClick={() => api.getBenchmarkReports().then(setReports)}>Browse the reports</Btn>
          : <label className="flex items-center gap-2 text-xs"><input type="checkbox" checked={onlyFlagged} onChange={e => setOnlyFlagged(e.target.checked)} /> Only flagged or wrong-count reports</label>}
      </div>
      {reports && (
        <div className="mt-3 max-h-96 space-y-2 overflow-y-auto">
          {shown.map((r, i) => (
            <div key={i} className="rounded-lg border border-[var(--border)] bg-[var(--bg-surface)] p-3 text-xs">
              <div className="mb-1 flex flex-wrap items-center gap-2 font-mono text-[10px] text-[var(--text-muted)]">
                <span>{r.dataset} / {r.clip} / frame {r.frame}</span>
                <span>· {r.context.classified_event}</span>
                <span>· {r.context.persons_detected} persons detected</span>
                <span className={r.verifier_pass ? 'text-[var(--success)]' : 'text-[var(--danger)]'}>
                  · verifier: {r.verifier_pass ? 'accepted' : `flagged (${r.violations.join(', ')})`}
                </span>
              </div>
              <p className="leading-relaxed text-[var(--text-primary)]">{r.report}</p>
            </div>
          ))}
          {!shown.length && <p className="text-xs text-[var(--text-muted)]">No reports match.</p>}
        </div>
      )}
    </Panel>
  )
}
