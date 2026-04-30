import { useEffect, useRef, useState } from 'react';
import { Loader2, AlertCircle, Play, CheckCircle } from 'lucide-react';
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid,
  Tooltip, Legend, ResponsiveContainer,
} from 'recharts';
import {
  runOFATForJob, getOFATStatus, getOFATJobResults,
} from '../api/client';
import type {
  OFATJobRow, OFATJobResult, OFATStatus,
} from '../api/client';

// ── Palette ───────────────────────────────────────────────────────────────────

const PALETTE = [
  '#6366f1','#f59e0b','#10b981','#ef4444',
  '#8b5cf6','#06b6d4','#f97316','#84cc16',
];

const DIM_LABELS: Record<string, string> = {
  density:           'Density ρ',
  size:              'Size |D|',
  avg_length:        'Avg Length l̄',
  noise:             'Noise η',
  decouple_ratio:    'Decoupling Ratio rᵤ',
  max_quantity:      'Max Quantity Q_max',
  utility_threshold: 'Utility Threshold δ (fraction of total TU)',
  profit_variance:   'Profit Distribution',
  vocabulary:        'Vocabulary |I|',
  num_patterns:      'Planted Patterns P',
};

// Dims whose values are categorical strings — x axis must not be coerced to numbers.
const CATEGORICAL_DIMS = new Set(['profit_variance']);

// ── Chart helpers ─────────────────────────────────────────────────────────────

interface Series { key: string; label: string; color: string }
interface ChartPoint { x: number | string; [k: string]: number | string | null }

function buildJobCharts(rows: OFATJobRow[], mode: 'fim' | 'huim') {
  // FIM sweeps multiple support thresholds per variant → group series by
  // (algorithm, threshold). HUIM derives an adaptive utility threshold per
  // variant, so threshold itself varies along x — group series by algorithm
  // alone, otherwise every variant becomes its own single-point series.
  const useThreshold = mode === 'fim';

  const comboSet = new Map<string, { algorithm: string; threshold: number | null }>();
  rows.forEach((r) => {
    const k = useThreshold ? `${r.algorithm}@${r.support_threshold}` : r.algorithm;
    if (!comboSet.has(k)) {
      comboSet.set(k, { algorithm: r.algorithm, threshold: useThreshold ? r.support_threshold : null });
    }
  });

  const series: Series[] = [...comboSet.entries()].map(([k, { algorithm, threshold }], i) => ({
    key:   k,
    label: useThreshold ? `${algorithm} θ=${threshold}` : algorithm,
    color: PALETTE[i % PALETTE.length],
  }));

  const dimName = rows[0]?.dimension ?? '';
  const isCategorical = CATEGORICAL_DIMS.has(dimName);
  const xVals = [...new Set(rows.map((r) => r.value))].sort((a, b) => {
    if (isCategorical) return String(a).localeCompare(String(b));
    const na = Number(a), nb = Number(b);
    if (!isNaN(na) && !isNaN(nb)) return na - nb;
    return String(a).localeCompare(String(b));
  });

  function pts(getter: (r: OFATJobRow) => number | null): ChartPoint[] {
    return xVals.map((xv) => {
      const pt: ChartPoint = { x: xv };
      series.forEach(({ key }) => {
        let row: OFATJobRow | undefined;
        if (useThreshold) {
          const [alg, thr] = key.split('@');
          row = rows.find(
            (r) => r.value === xv && r.algorithm === alg && String(r.support_threshold) === thr
          );
        } else {
          row = rows.find((r) => r.value === xv && r.algorithm === key);
        }
        if (row) pt[key] = getter(row);
      });
      return pt;
    });
  }

  return {
    runtimePts:  pts((r) => r.runtime_ms),
    patternPts:  pts((r) => r.num_patterns),
    recallPts:   pts((r) => r.recall),
    series,
  };
}

// ── Sub-chart ─────────────────────────────────────────────────────────────────

function TrendChart({
  title, yLabel, points, series, xLabel, yFmt = String,
}: {
  title: string; yLabel: string;
  points: ChartPoint[]; series: Series[];
  xLabel: string; yFmt?: (v: number) => string;
}) {
  return (
    <div>
      <h4 className="text-xs font-semibold text-slate-600 uppercase tracking-wide mb-2">{title}</h4>
      <ResponsiveContainer width="100%" height={220}>
        <LineChart data={points} margin={{ top: 4, right: 16, left: 4, bottom: 24 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
          <XAxis
            dataKey="x"
            tick={{ fontSize: 10, fill: '#64748b' }}
            label={{ value: xLabel, position: 'insideBottom', offset: -8, fontSize: 10, fill: '#94a3b8' }}
          />
          <YAxis
            tick={{ fontSize: 10, fill: '#64748b' }}
            tickFormatter={yFmt}
            label={{ value: yLabel, angle: -90, position: 'insideLeft', offset: 12, fontSize: 10, fill: '#94a3b8' }}
            width={52}
          />
          <Tooltip contentStyle={{ fontSize: 11, borderRadius: 8 }} formatter={(v, n) => [yFmt(v as number), n]} />
          <Legend wrapperStyle={{ fontSize: 10, paddingTop: 4 }} />
          {series.map(({ key, label, color }) => (
            <Line key={key} type="monotone" dataKey={key} name={label}
              stroke={color} strokeWidth={2} dot={{ r: 3 }} activeDot={{ r: 5 }} connectNulls />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

// ── Main component ────────────────────────────────────────────────────────────

interface Props { jobId: string; mode: 'fim' | 'huim' }

export default function OFATPanel({ jobId, mode }: Props) {
  // Per-job state
  const [ofatStatus,  setOfatStatus]  = useState<OFATStatus | null>(null);
  const [jobResult,   setJobResult]   = useState<OFATJobResult | null>(null);
  const [selectedDim, setSelectedDim] = useState<string>('');
  const [starting,    setStarting]    = useState(false);
  const [jobError,    setJobError]    = useState<string | null>(null);
  const pollRef = useRef<ReturnType<typeof setInterval> | null>(null);

  // ── Check existing per-job status on mount ──────────────────────────────
  useEffect(() => {
    getOFATStatus(jobId).then((s) => {
      setOfatStatus(s);
      if (s.status === 'done') loadJobResult();
      else if (s.status === 'running') startPolling();
    }).catch(() => {});
  }, [jobId]);

  // ── Per-job helpers ───────────────────────────────────────────────────────
  function loadJobResult() {
    getOFATJobResults(jobId).then((r) => {
      setJobResult(r);
      const first = Object.keys(r.dimensions)[0];
      if (first) setSelectedDim(first);
    }).catch(() => {});
  }

  function startPolling() {
    if (pollRef.current) return;
    pollRef.current = setInterval(async () => {
      try {
        const s = await getOFATStatus(jobId);
        setOfatStatus(s);
        if (s.status === 'done') {
          clearInterval(pollRef.current!);
          pollRef.current = null;
          loadJobResult();
        } else if (s.status === 'error') {
          clearInterval(pollRef.current!);
          pollRef.current = null;
          setJobError(s.error ?? 'Unknown error');
        }
      } catch { /* ignore */ }
    }, 2000);
  }

  useEffect(() => () => { if (pollRef.current) clearInterval(pollRef.current); }, []);

  async function handleRun() {
    setStarting(true);
    setJobError(null);
    try {
      await runOFATForJob(jobId);
      setOfatStatus({ job_id: jobId, status: 'running', progress: 0, error: null });
      startPolling();
    } catch (e: unknown) {
      setJobError(e instanceof Error ? e.message : 'Failed to start');
    } finally {
      setStarting(false);
    }
  }

  // ── Render ────────────────────────────────────────────────────────────────

  // Per-job chart data
  const jobRows      = jobResult && selectedDim ? jobResult.dimensions[selectedDim] ?? [] : [];
  const jobCharts    = jobRows.length > 0 ? buildJobCharts(jobRows, mode) : null;
  const jobDimLabel  = DIM_LABELS[selectedDim] ?? selectedDim;

  const isRunning = ofatStatus?.status === 'running';
  const isDone    = ofatStatus?.status === 'done' || !!jobResult;
  const pct       = Math.round((ofatStatus?.progress ?? 0) * 100);

  return (
    <div className="space-y-8">

      {/* ── Section 1: Per-job real SPMF results ─────────────────────────── */}
      <section>
        <div className="flex items-center justify-between mb-3">
          <h3 className="text-xs font-bold text-slate-700 uppercase tracking-wide">
            Real SPMF Results — This Job
          </h3>

          {!isDone && !isRunning && (
            <button
              onClick={handleRun}
              disabled={starting}
              className="flex items-center gap-1.5 text-xs font-medium px-3 py-1.5 rounded-lg bg-indigo-500 text-white hover:bg-indigo-600 disabled:opacity-50 transition-colors"
            >
              {starting ? <Loader2 size={12} className="animate-spin" /> : <Play size={12} />}
              Run OFAT Experiments
            </button>
          )}

          {isDone && (
            <span className="flex items-center gap-1 text-xs text-green-600 font-medium">
              <CheckCircle size={13} /> Done
            </span>
          )}
        </div>

        {jobError && (
          <div className="flex items-center gap-2 text-red-500 text-xs mb-3">
            <AlertCircle size={13} /> {jobError}
          </div>
        )}

        {isRunning && (
          <div className="mb-4">
            <div className="flex justify-between text-xs text-slate-500 mb-1">
              <span className="flex items-center gap-1">
                <Loader2 size={12} className="animate-spin" /> Generating variant datasets &amp; running SPMF…
              </span>
              <span>{pct}%</span>
            </div>
            <div className="w-full bg-slate-100 rounded-full h-1.5">
              <div
                className="bg-indigo-500 h-1.5 rounded-full transition-all duration-500"
                style={{ width: `${pct}%` }}
              />
            </div>
          </div>
        )}

        {!isDone && !isRunning && !jobError && (
          <p className="text-xs text-slate-400 py-4 text-center">
            Click "Run OFAT Experiments" to generate real trend curves using SPMF on this job's config.
          </p>
        )}

        {isDone && jobResult && (
          <>
            {/* Dimension selector */}
            <div className="flex items-center gap-2 mb-4">
              <span className="text-xs font-medium text-slate-500 uppercase tracking-wide">Dimension</span>
              <select
                value={selectedDim}
                onChange={(e) => setSelectedDim(e.target.value)}
                className="text-xs border border-slate-200 rounded-lg px-2 py-1.5 text-slate-700 bg-white focus:outline-none focus:ring-2 focus:ring-indigo-300"
              >
                {Object.keys(jobResult.dimensions).map((d) => (
                  <option key={d} value={d}>{DIM_LABELS[d] ?? d}</option>
                ))}
              </select>
            </div>

            {jobCharts && (() => {
              // Hide the recall chart when no row has a real recall value
              // (config defines no planted patterns / HUIs). A flat 100%
              // line was previously rendered, which is misleading.
              const hasRecall = jobRows.some((r) => r.recall !== null);
              const hasCapped = jobRows.some((r) => r.capped);
              const hasError  = jobRows.some((r) => r.error);
              return (
                <div className="space-y-8">
                  {hasCapped && (
                    <div className="text-xs text-amber-600 bg-amber-50 border border-amber-200 rounded-lg px-3 py-2">
                      One or more variants returned more HUIs than the streaming cap;
                      the displayed count is the cap, not the true total.
                    </div>
                  )}
                  {hasError && mode === 'huim' && (
                    <div className="text-xs text-red-600 bg-red-50 border border-red-200 rounded-lg px-3 py-2">
                      Some variants failed (timeout or SPMF error). They appear as missing points.
                    </div>
                  )}
                  <TrendChart title="Algorithm Runtime (ms)" yLabel="ms"
                    points={jobCharts.runtimePts} series={jobCharts.series} xLabel={jobDimLabel}
                    yFmt={(v) => v == null ? '' : v >= 1000 ? `${(v/1000).toFixed(1)}s` : `${v.toFixed(0)}ms`} />
                  <TrendChart
                    title={mode === 'huim' ? 'Number of HUIs Extracted' : 'Number of Patterns Extracted'}
                    yLabel={mode === 'huim' ? '#HUIs' : '#patterns'}
                    points={jobCharts.patternPts} series={jobCharts.series} xLabel={jobDimLabel}
                    yFmt={(v) => v == null ? '' : v.toLocaleString()} />
                  {hasRecall ? (
                    <TrendChart
                      title={mode === 'huim' ? 'Recall on Planted HUIs' : 'Recall on Planted Patterns'}
                      yLabel="recall"
                      points={jobCharts.recallPts} series={jobCharts.series} xLabel={jobDimLabel}
                      yFmt={(v) => v == null ? '' : `${(v * 100).toFixed(0)}%`} />
                  ) : (
                    <div className="text-xs text-slate-400 italic">
                      Recall chart hidden — no planted {mode === 'huim' ? 'HUIs' : 'patterns'} in the base config.
                    </div>
                  )}
                </div>
              );
            })()}
          </>
        )}
      </section>

    </div>
  );
}
