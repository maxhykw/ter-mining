import { useEffect, useState } from 'react';
import { Loader2, AlertCircle, CheckCircle, XCircle } from 'lucide-react';
import {
  ScatterChart,
  Scatter,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
  BarChart,
  Bar,
  Cell,
  ReferenceLine,
} from 'recharts';
import { downloadUrl } from '../api/client';

// ── Types ─────────────────────────────────────────────────────────────────────

interface MetricResult {
  target: number;
  actual: number;
  error_percent: number;
  pass: boolean;
}

interface ProfitIntegrity {
  total_items: number;
  missing_profits: number;
  pass: boolean;
}

interface Step1 {
  num_transactions: MetricResult;
  num_items: MetricResult;
  avg_length: MetricResult;
  density: MetricResult;
  total_utility?: number;
  profit_integrity?: ProfitIntegrity;
  overall_pass: boolean;
}

interface Step2 {
  powerlaw_alpha: { value: number; valid_range: [number, number]; pass: boolean };
  powerlaw_fit: { xmin: number; ks_statistic: number };
  length_skewness: { value: number; threshold: number; pass: boolean };
  profit_80_20?: { top_20_percent_share: number; threshold: number; pass: boolean; message: string };
  overall_pass: boolean;
}

interface ValidationData {
  step1_structural: Step1;
  step2_statistical: Step2;
}

// ── Helpers ───────────────────────────────────────────────────────────────────

async function fetchJson<T>(url: string): Promise<T> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json() as Promise<T>;
}

async function fetchText(url: string): Promise<string> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.text();
}

function PassBadge({ pass }: { pass: boolean }) {
  return pass ? (
    <span className="inline-flex items-center gap-1 text-xs font-semibold px-2 py-0.5 rounded-full bg-green-100 text-green-700">
      <CheckCircle size={11} /> PASS
    </span>
  ) : (
    <span className="inline-flex items-center gap-1 text-xs font-semibold px-2 py-0.5 rounded-full bg-red-100 text-red-700">
      <XCircle size={11} /> FAIL
    </span>
  );
}

// Colour error % cell: green ≤ half-threshold, orange ≤ threshold, red > threshold
function errorColor(errPct: number, thresholdPct: number): string {
  if (errPct <= thresholdPct * 0.5) return 'text-green-600 font-semibold';
  if (errPct <= thresholdPct)       return 'text-amber-600 font-semibold';
  return 'text-red-600 font-semibold';
}

const STEP1_META: {
  key: keyof Omit<Step1, 'overall_pass'>;
  label: string;
  threshold: number;
  fmt: (v: number) => string;
}[] = [
  { key: 'num_transactions', label: 'Transactions |D|',   threshold: 1,  fmt: (v) => v.toLocaleString() },
  { key: 'num_items',        label: 'Items |I|',          threshold: 5,  fmt: (v) => v.toLocaleString() },
  { key: 'avg_length',       label: 'Avg Length l̄',       threshold: 10, fmt: (v) => v.toFixed(2) },
  { key: 'density',          label: 'Density ρ',          threshold: 15, fmt: (v) => v.toFixed(5) },
];

// ── Log-log rank-frequency chart data ─────────────────────────────────────────

interface RankPoint { rank: number; freq: number }

function buildRankFreq(raw: string): RankPoint[] {
  const freqMap = new Map<string, number>();
  for (const line of raw.trim().split('\n').filter(Boolean)) {
    for (const id of line.trim().split(/\s+/)) {
      freqMap.set(id, (freqMap.get(id) ?? 0) + 1);
    }
  }
  return [...freqMap.values()]
    .sort((a, b) => b - a)
    .map((freq, i) => ({ rank: i + 1, freq }));
}

interface LenPoint { length: number; count: number }

function buildLengths(raw: string): LenPoint[] {
  const map = new Map<number, number>();
  for (const line of raw.trim().split('\n').filter(Boolean)) {
    const len = line.trim().split(/\s+/).length;
    map.set(len, (map.get(len) ?? 0) + 1);
  }
  return [...map.entries()].sort((a, b) => a[0] - b[0]).map(([length, count]) => ({ length, count }));
}

// Custom log-scale tick formatter
function logTick(v: number) {
  return v >= 1000 ? `${(v / 1000).toFixed(0)}k` : String(v);
}

// ── Main component ─────────────────────────────────────────────────────────────

interface ProfitPoint { rank: number; profit: number }

function buildProfitPoints(raw: string): ProfitPoint[] {
  const profits: number[] = [];
  for (const line of raw.trim().split('\n').filter(Boolean)) {
    const parts = line.trim().split(/\s+/);
    if (parts.length >= 2) {
      const p = parseInt(parts[1]);
      if (!isNaN(p)) profits.push(p);
    }
  }
  return profits
    .sort((a, b) => b - a)
    .map((profit, i) => ({ rank: i + 1, profit }));
}

interface Props {
  jobId: string;
  hasValidation: boolean;
  mode: 'fim' | 'huim';
}

export default function ValidationPanel({ jobId, hasValidation, mode }: Props) {
  const [vdata, setVdata]           = useState<ValidationData | null>(null);
  const [rankFreq, setRankFreq]     = useState<RankPoint[]>([]);
  const [lengths,  setLengths]      = useState<LenPoint[]>([]);
  const [profitPoints, setProfits]  = useState<ProfitPoint[]>([]);
  const [loading,  setLoading]      = useState(true);
  const [error,    setError]        = useState<string | null>(null);

  useEffect(() => {
    if (!hasValidation) { setLoading(false); return; }
    let cancelled = false;

    async function load() {
      try {
        setLoading(true);
        setError(null);

        const fetches: Promise<string>[] = [
          fetchText(downloadUrl(jobId, 'dataset')),
        ];
        if (mode === 'huim') {
          fetches.push(fetchText(downloadUrl(jobId, 'profits')).catch(() => ''));
        }

        const [vd, raw, profitsRaw] = await Promise.all([
          fetchJson<ValidationData>(downloadUrl(jobId, 'validation')),
          ...fetches,
        ] as [Promise<ValidationData>, Promise<string>, Promise<string>?]);

        if (!cancelled) {
          setVdata(vd);
          setRankFreq(buildRankFreq(raw));
          setLengths(buildLengths(raw));
          if (profitsRaw) setProfits(buildProfitPoints(profitsRaw));
        }
      } catch (err) {
        if (!cancelled) setError(err instanceof Error ? err.message : 'Failed to load');
      } finally {
        if (!cancelled) setLoading(false);
      }
    }

    load();
    return () => { cancelled = true; };
  }, [jobId, hasValidation, mode]);

  if (!hasValidation) {
    return (
      <p className="text-sm text-slate-400 py-6 text-center">
        Validation file not available for this job.
      </p>
    );
  }

  if (loading) {
    return (
      <div className="flex items-center gap-2 text-slate-500 text-sm py-6 justify-center">
        <Loader2 size={16} className="animate-spin" /> Running validation…
      </div>
    );
  }

  if (error) {
    return (
      <div className="flex items-center gap-2 text-red-500 text-sm py-4">
        <AlertCircle size={15} /> {error}
      </div>
    );
  }

  if (!vdata) return null;

  const s1 = vdata.step1_structural;
  const s2 = vdata.step2_statistical;

  return (
    <div className="space-y-8">

      {/* ── STEP 1: Structural validation ────────────────────────────────── */}
      <section>
        <div className="flex items-center justify-between mb-3">
          <h3 className="text-xs font-bold text-slate-700 uppercase tracking-wide">
            Step 1 — Structural Validation
          </h3>
          <PassBadge pass={s1.overall_pass} />
        </div>

        <div className="overflow-x-auto rounded-lg border border-slate-200">
          <table className="w-full text-sm border-collapse">
            <thead>
              <tr className="bg-slate-50">
                {['Parameter', 'Target', 'Actual', 'Error', 'Threshold', 'Result'].map((h) => (
                  <th key={h} className="px-3 py-2 text-left font-medium text-slate-600 border-b border-slate-200 text-xs">
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {STEP1_META.map(({ key, label, threshold, fmt }, i) => {
                const m = s1[key] as MetricResult;
                return (
                  <tr key={key} className={i % 2 === 0 ? 'bg-white' : 'bg-slate-50'}>
                    <td className="px-3 py-2 font-medium text-slate-700 text-xs">{label}</td>
                    <td className="px-3 py-2 font-mono text-xs tabular-nums text-slate-500">{fmt(m.target)}</td>
                    <td className="px-3 py-2 font-mono text-xs tabular-nums text-slate-800 font-semibold">{fmt(m.actual)}</td>
                    <td className={`px-3 py-2 font-mono text-xs tabular-nums ${errorColor(m.error_percent, threshold)}`}>
                      {m.error_percent.toFixed(2)}%
                    </td>
                    <td className="px-3 py-2 text-xs text-slate-400 tabular-nums">&lt; {threshold}%</td>
                    <td className="px-3 py-2"><PassBadge pass={m.pass} /></td>
                  </tr>
                );
              })}
              {/* HUIM-only: profit integrity */}
              {s1.profit_integrity && (
                <tr className={STEP1_META.length % 2 === 0 ? 'bg-white' : 'bg-slate-50'}>
                  <td className="px-3 py-2 font-medium text-slate-700 text-xs">Profit Integrity</td>
                  <td className="px-3 py-2 font-mono text-xs tabular-nums text-slate-500">—</td>
                  <td className="px-3 py-2 font-mono text-xs tabular-nums text-slate-800 font-semibold">
                    {s1.profit_integrity.missing_profits === 0
                      ? `${s1.profit_integrity.total_items} items`
                      : `${s1.profit_integrity.missing_profits} missing`}
                  </td>
                  <td className="px-3 py-2 font-mono text-xs tabular-nums text-slate-400">—</td>
                  <td className="px-3 py-2 text-xs text-slate-400">0 missing</td>
                  <td className="px-3 py-2"><PassBadge pass={s1.profit_integrity.pass} /></td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
        <div className="flex items-center justify-between mt-2">
          <p className="text-xs text-slate-400">
            Thresholds from TER_DS §2.3: |D| &lt;1%, |I| &lt;5%, l̄ &lt;10%, ρ &lt;15%
          </p>
          {s1.total_utility != null && (
            <p className="text-xs text-slate-500">
              Total dataset utility:{' '}
              <span className="font-mono font-semibold text-slate-700">
                {s1.total_utility.toLocaleString()}
              </span>
            </p>
          )}
        </div>
      </section>

      {/* ── STEP 2: Statistical validation ───────────────────────────────── */}
      <section>
        <div className="flex items-center justify-between mb-3">
          <h3 className="text-xs font-bold text-slate-700 uppercase tracking-wide">
            Step 2 — Statistical Validation
          </h3>
          <PassBadge pass={s2.overall_pass} />
        </div>

        {/* Metric summary cards */}
        <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 mb-6">
          {/* Power-law α */}
          <div className={`rounded-xl border p-3 text-center ${s2.powerlaw_alpha.pass ? 'bg-green-50 border-green-200' : 'bg-red-50 border-red-200'}`}>
            <div className="text-xs font-medium text-slate-500 mb-1">Power-law α</div>
            <div className="text-2xl font-bold text-slate-800 tabular-nums">{s2.powerlaw_alpha.value}</div>
            <div className="text-xs text-slate-400 mt-1">
              valid range [{s2.powerlaw_alpha.valid_range[0]}, {s2.powerlaw_alpha.valid_range[1]}]
            </div>
            <div className="mt-2"><PassBadge pass={s2.powerlaw_alpha.pass} /></div>
          </div>

          {/* KS statistic */}
          <div className="rounded-xl border border-slate-200 bg-slate-50 p-3 text-center">
            <div className="text-xs font-medium text-slate-500 mb-1">KS Statistic</div>
            <div className="text-2xl font-bold text-slate-800 tabular-nums">{s2.powerlaw_fit.ks_statistic}</div>
            <div className="text-xs text-slate-400 mt-1">xmin = {s2.powerlaw_fit.xmin}</div>
          </div>

          {/* Length skewness */}
          <div className={`rounded-xl border p-3 text-center ${s2.length_skewness.pass ? 'bg-green-50 border-green-200' : 'bg-red-50 border-red-200'}`}>
            <div className="text-xs font-medium text-slate-500 mb-1">Length Skewness</div>
            <div className="text-2xl font-bold text-slate-800 tabular-nums">{s2.length_skewness.value}</div>
            <div className="text-xs text-slate-400 mt-1">threshold ≥ {s2.length_skewness.threshold}</div>
            <div className="mt-2"><PassBadge pass={s2.length_skewness.pass} /></div>
          </div>

          {/* 80/20 rule (HUIM only) */}
          {s2.profit_80_20 && (
            <div className={`rounded-xl border p-3 text-center col-span-2 sm:col-span-1 ${s2.profit_80_20.pass ? 'bg-green-50 border-green-200' : 'bg-red-50 border-red-200'}`}>
              <div className="text-xs font-medium text-slate-500 mb-1">80/20 Rule</div>
              <div className="text-2xl font-bold text-slate-800 tabular-nums">
                {(s2.profit_80_20.top_20_percent_share * 100).toFixed(1)}%
              </div>
              <div className="text-xs text-slate-400 mt-1">top-20% profit share</div>
              <div className="mt-2"><PassBadge pass={s2.profit_80_20.pass} /></div>
            </div>
          )}
        </div>

        {/* Log-log rank-frequency chart */}
        {rankFreq.length > 0 && (
          <div className="mb-6">
            <div className="flex items-baseline justify-between mb-2">
              <h4 className="text-xs font-semibold text-slate-600 uppercase tracking-wide">
                Item Frequency — Log-Log (Rank vs Count)
              </h4>
              <span className="text-xs text-slate-400">
                α ≈ {s2.powerlaw_alpha.value} (slope of the log-log line)
              </span>
            </div>
            <ResponsiveContainer width="100%" height={220}>
              <ScatterChart margin={{ top: 4, right: 12, left: 8, bottom: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                <XAxis
                  dataKey="rank"
                  type="number"
                  scale="log"
                  domain={['auto', 'auto']}
                  tickFormatter={logTick}
                  tick={{ fontSize: 10, fill: '#64748b' }}
                  label={{ value: 'Rank (log)', position: 'insideBottomRight', offset: -4, fontSize: 10, fill: '#94a3b8' }}
                />
                <YAxis
                  dataKey="freq"
                  type="number"
                  scale="log"
                  domain={['auto', 'auto']}
                  tickFormatter={logTick}
                  tick={{ fontSize: 10, fill: '#64748b' }}
                  label={{ value: 'Count (log)', angle: -90, position: 'insideLeft', offset: 12, fontSize: 10, fill: '#94a3b8' }}
                  width={44}
                />
                <Tooltip
                  contentStyle={{ fontSize: 11, borderRadius: 8 }}
                  formatter={(v, name) => [(v as number).toLocaleString(), name === 'freq' ? 'occurrences' : String(name)]}
                  labelFormatter={() => ''}
                  cursor={{ strokeDasharray: '3 3' }}
                />
                <Scatter
                  data={rankFreq}
                  fill="#6366f1"
                  opacity={0.7}
                  r={2}
                />
              </ScatterChart>
            </ResponsiveContainer>
            <p className="text-xs text-slate-400 text-center mt-1">
              A straight line on a log-log plot confirms power-law (Zipf) behaviour
            </p>
          </div>
        )}

        {/* Length distribution with skewness annotation */}
        {lengths.length > 0 && (
          <div>
            <div className="flex items-baseline justify-between mb-2">
              <h4 className="text-xs font-semibold text-slate-600 uppercase tracking-wide">
                Transaction Length Distribution
              </h4>
              <span className="text-xs text-slate-400">
                skewness = {s2.length_skewness.value}
                {s2.length_skewness.pass
                  ? ' ✓ right-skewed'
                  : ' ✗ not right-skewed'}
              </span>
            </div>
            <ResponsiveContainer width="100%" height={200}>
              <BarChart data={lengths} margin={{ top: 4, right: 12, left: 0, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                <XAxis
                  dataKey="length"
                  tick={{ fontSize: 10, fill: '#64748b' }}
                  label={{ value: 'items / transaction', position: 'insideBottom', offset: -2, fontSize: 10, fill: '#94a3b8' }}
                />
                <YAxis tick={{ fontSize: 10, fill: '#64748b' }} width={40} />
                <Tooltip
                  contentStyle={{ fontSize: 11, borderRadius: 8 }}
                  formatter={(v) => [(v as number).toLocaleString(), 'transactions']}
                  labelFormatter={(l) => `Length: ${l}`}
                />
                {/* Mean line */}
                <ReferenceLine
                  x={Math.round(lengths.reduce((s, d) => s + d.length * d.count, 0) /
                    lengths.reduce((s, d) => s + d.count, 0))}
                  stroke="#f59e0b"
                  strokeDasharray="4 2"
                  label={{ value: 'mean', fill: '#f59e0b', fontSize: 10, position: 'top' }}
                />
                <Bar dataKey="count" radius={[3, 3, 0, 0]}>
                  {lengths.map((_, i) => (
                    <Cell key={i} fill={i === 0 ? '#818cf8' : '#6366f1'} opacity={0.85} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
            <p className="text-xs text-slate-400 text-center mt-1">
              Right skew (long tail to the right) indicates most transactions are short
              with occasional long ones
            </p>
          </div>
        )}

        {/* Profit distribution chart (HUIM only) */}
        {s2.profit_80_20 && profitPoints.length > 0 && (() => {
          const n = profitPoints.length;
          const boundary20 = Math.max(1, Math.round(n * 0.2));
          const displayCount = Math.min(80, n);
          const display = profitPoints.slice(0, displayCount);
          const boundaryInDisplay = Math.min(boundary20, displayCount);

          return (
            <div>
              <div className="flex items-baseline justify-between mb-2">
                <h4 className="text-xs font-semibold text-slate-600 uppercase tracking-wide">
                  Profit Distribution (Sorted Descending)
                </h4>
                <span className="text-xs text-slate-400">
                  top 20% ({boundary20}/{n} items) →{' '}
                  {(s2.profit_80_20.top_20_percent_share * 100).toFixed(1)}% of total profit
                </span>
              </div>
              <ResponsiveContainer width="100%" height={200}>
                <BarChart data={display} margin={{ top: 4, right: 12, left: 0, bottom: 8 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                  <XAxis
                    dataKey="rank"
                    tick={{ fontSize: 10, fill: '#64748b' }}
                    label={{ value: 'Item rank (by profit)', position: 'insideBottom', offset: -2, fontSize: 10, fill: '#94a3b8' }}
                  />
                  <YAxis tick={{ fontSize: 10, fill: '#64748b' }} width={40} />
                  <Tooltip
                    contentStyle={{ fontSize: 11, borderRadius: 8 }}
                    formatter={(v) => [(v as number).toLocaleString(), 'profit']}
                    labelFormatter={(l) => `Rank: ${l}`}
                  />
                  <ReferenceLine
                    x={boundaryInDisplay}
                    stroke="#f59e0b"
                    strokeDasharray="4 2"
                    label={{ value: '20%', fill: '#f59e0b', fontSize: 10, position: 'top' }}
                  />
                  <Bar dataKey="profit" radius={[2, 2, 0, 0]}>
                    {display.map((_, i) => (
                      <Cell
                        key={i}
                        fill={i < boundaryInDisplay ? '#6366f1' : '#c7d2fe'}
                        opacity={0.9}
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
              <p className="text-xs text-slate-400 text-center mt-1">
                {n > displayCount ? `Showing top ${displayCount} of ${n} items — ` : ''}
                Darker bars (left of dotted line) are the top-20% items by profit
              </p>
            </div>
          );
        })()}
      </section>

    </div>
  );
}
