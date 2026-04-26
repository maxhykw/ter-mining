import { useEffect, useState } from 'react';
import { Loader2, AlertCircle } from 'lucide-react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
  Cell,
} from 'recharts';
import { downloadUrl } from '../api/client';

interface Props {
  jobId: string;
  hasItemNames: boolean;
}

interface FreqEntry {
  name: string;
  count: number;
}

interface DatasetStats {
  numTransactions: number;
  numItems: number;
  totalOccurrences: number;
  avgLength: number;
  medianLength: number;
  minLength: number;
  maxLength: number;
  density: number;
  p90Length: number;
}

interface ParetoRow {
  label: string;
  topItemCount: number;
  topItemPct: number;
  occurrenceShare: number;
}

const TOP_N = 25; // top N most frequent items to show

async function fetchText(url: string): Promise<string> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.text();
}

async function fetchJson<T>(url: string): Promise<T> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json() as Promise<T>;
}

function percentile(sorted: number[], p: number): number {
  const idx = Math.floor((p / 100) * (sorted.length - 1));
  return sorted[Math.max(0, Math.min(idx, sorted.length - 1))];
}

function computeCharts(
  raw: string,
  names: Record<string, string>
): { freq: FreqEntry[]; stats: DatasetStats; pareto: ParetoRow[] } {
  const lines = raw.trim().split('\n').filter(Boolean);

  const freqMap = new Map<string, number>(); // label → count
  const idFreqMap = new Map<string, number>(); // raw id → count
  const lengths: number[] = [];

  for (const line of lines) {
    const ids = line.trim().split(/\s+/).filter(Boolean);
    lengths.push(ids.length);
    for (const id of ids) {
      idFreqMap.set(id, (idFreqMap.get(id) ?? 0) + 1);
      const label = names[id] ?? `#${id}`;
      freqMap.set(label, (freqMap.get(label) ?? 0) + 1);
    }
  }

  // ── Frequency chart ──────────────────────────────────────────────────────
  const freq: FreqEntry[] = [...freqMap.entries()]
    .sort((a, b) => b[1] - a[1])
    .slice(0, TOP_N)
    .map(([name, count]) => ({ name, count }));

  // ── Dataset statistics ───────────────────────────────────────────────────
  const numTransactions = lines.length;
  const numItems = idFreqMap.size;
  const totalOccurrences = lengths.reduce((s, l) => s + l, 0);
  const avgLength = totalOccurrences / numTransactions;
  const sortedLengths = [...lengths].sort((a, b) => a - b);
  const stats: DatasetStats = {
    numTransactions,
    numItems,
    totalOccurrences,
    avgLength,
    medianLength: percentile(sortedLengths, 50),
    minLength: sortedLengths[0],
    maxLength: sortedLengths[sortedLengths.length - 1],
    p90Length: percentile(sortedLengths, 90),
    density: totalOccurrences / (numTransactions * numItems),
  };

  // ── Pareto (item coverage) ───────────────────────────────────────────────
  const sortedFreqs = [...idFreqMap.values()].sort((a, b) => b - a);
  const thresholds = [0.01, 0.05, 0.10, 0.20, 0.50];
  const pareto: ParetoRow[] = thresholds.map((pct) => {
    const topN = Math.max(1, Math.round(pct * numItems));
    const topOcc = sortedFreqs.slice(0, topN).reduce((s, v) => s + v, 0);
    return {
      label: `Top ${(pct * 100).toFixed(0)}%`,
      topItemCount: topN,
      topItemPct: pct * 100,
      occurrenceShare: topOcc / totalOccurrences,
    };
  });

  return { freq, stats, pareto };
}

// Truncate long item names for axis labels
function shortLabel(name: string): string {
  return name.length > 12 ? name.slice(0, 11) + '…' : name;
}

export default function ChartsPanel({ jobId, hasItemNames }: Props) {
  const [freq,   setFreq]   = useState<FreqEntry[]>([]);
  const [stats,  setStats]  = useState<DatasetStats | null>(null);
  const [pareto, setPareto] = useState<ParetoRow[]>([]);
  const [loading, setLoading] = useState(true);
  const [error,   setError]  = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;

    async function load() {
      try {
        setLoading(true);
        setError(null);

        const raw = await fetchText(downloadUrl(jobId, 'dataset'));

        let names: Record<string, string> = {};
        if (hasItemNames) {
          try {
            names = await fetchJson<Record<string, string>>(
              downloadUrl(jobId, 'item_names')
            );
          } catch {
            // fall back to raw IDs
          }
        }

        const charts = computeCharts(raw, names);
        if (!cancelled) {
          setFreq(charts.freq);
          setStats(charts.stats);
          setPareto(charts.pareto);
        }
      } catch (err) {
        if (!cancelled) setError(err instanceof Error ? err.message : 'Failed to load');
      } finally {
        if (!cancelled) setLoading(false);
      }
    }

    load();
    return () => { cancelled = true; };
  }, [jobId, hasItemNames]);

  if (loading) {
    return (
      <div className="flex items-center gap-2 text-slate-500 text-sm py-6 justify-center">
        <Loader2 size={16} className="animate-spin" /> Computing distributions…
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

  return (
    <div className="space-y-8">

      {/* ── Dataset statistics cards ───────────────────────────────────────── */}
      {stats && (
        <div>
          <h3 className="text-xs font-semibold text-slate-600 uppercase tracking-wide mb-3">
            Dataset Statistics
          </h3>
          <div className="grid grid-cols-3 sm:grid-cols-4 gap-2">
            {[
              { label: 'Transactions',      value: stats.numTransactions.toLocaleString() },
              { label: 'Distinct Items',    value: stats.numItems.toLocaleString() },
              { label: 'Total Occurrences', value: stats.totalOccurrences.toLocaleString() },
              { label: 'Density ρ',         value: stats.density.toFixed(4) },
              { label: 'Avg Length',        value: stats.avgLength.toFixed(2) },
              { label: 'Median Length',     value: stats.medianLength.toString() },
              { label: 'P90 Length',        value: stats.p90Length.toString() },
              { label: 'Max Length',        value: stats.maxLength.toString() },
            ].map(({ label, value }) => (
              <div key={label} className="bg-slate-50 border border-slate-200 rounded-xl p-3 text-center">
                <div className="text-xs text-slate-400 mb-1 font-medium">{label}</div>
                <div className="text-lg font-bold text-slate-700 tabular-nums font-mono">{value}</div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* ── Item frequency distribution ────────────────────────────────────── */}
      <div>
        <h3 className="text-xs font-semibold text-slate-600 uppercase tracking-wide mb-3">
          Top {TOP_N} Most Frequent Items
        </h3>
        <ResponsiveContainer width="100%" height={240}>
          <BarChart data={freq} margin={{ top: 4, right: 8, left: 0, bottom: 60 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
            <XAxis
              dataKey="name"
              tick={{ fontSize: 10, fill: '#64748b' }}
              tickFormatter={shortLabel}
              angle={-45}
              textAnchor="end"
              interval={0}
            />
            <YAxis tick={{ fontSize: 10, fill: '#64748b' }} width={40} />
            <Tooltip
              contentStyle={{ fontSize: 12, borderRadius: 8 }}
              formatter={(v) => [(v as number).toLocaleString(), 'occurrences']}
            />
            <Bar dataKey="count" radius={[3, 3, 0, 0]}>
              {freq.map((_, i) => (
                <Cell
                  key={i}
                  fill={`hsl(${245 + i * 2}, ${80 - i}%, ${55 + i}%)`}
                />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
        <p className="text-xs text-slate-400 text-center mt-1">
          Power-law distribution — a few items dominate most transactions
        </p>
      </div>

      {/* ── Pareto / item coverage table ───────────────────────────────────── */}
      {pareto.length > 0 && stats && (
        <div>
          <h3 className="text-xs font-semibold text-slate-600 uppercase tracking-wide mb-3">
            Item Coverage (Pareto Analysis)
          </h3>
          <div className="overflow-x-auto rounded-lg border border-slate-200">
            <table className="w-full text-sm border-collapse">
              <thead>
                <tr className="bg-slate-50">
                  {['Item Group', '# Items', 'Share of Items', 'Share of Occurrences', 'Concentration'].map((h) => (
                    <th key={h} className="px-3 py-2 text-left font-medium text-slate-600 border-b border-slate-200 text-xs">
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {pareto.map((row, i) => {
                  const barWidth = Math.round(row.occurrenceShare * 100);
                  return (
                    <tr key={i} className={i % 2 === 0 ? 'bg-white' : 'bg-slate-50'}>
                      <td className="px-3 py-2 font-semibold text-slate-700 text-xs">{row.label}</td>
                      <td className="px-3 py-2 font-mono text-xs tabular-nums text-slate-500">
                        {row.topItemCount.toLocaleString()}
                      </td>
                      <td className="px-3 py-2 font-mono text-xs tabular-nums text-slate-500">
                        {row.topItemPct.toFixed(0)}%
                      </td>
                      <td className="px-3 py-2 font-mono text-xs tabular-nums font-semibold text-indigo-700">
                        {(row.occurrenceShare * 100).toFixed(1)}%
                      </td>
                      <td className="px-3 py-2 w-32">
                        <div className="flex items-center gap-1.5">
                          <div className="flex-1 h-2 bg-slate-100 rounded-full overflow-hidden">
                            <div
                              className="h-2 rounded-full bg-indigo-400"
                              style={{ width: `${barWidth}%` }}
                            />
                          </div>
                          <span className="text-xs text-slate-400 tabular-nums w-8 text-right">
                            {barWidth}%
                          </span>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <p className="text-xs text-slate-400 mt-2">
            A power-law distribution means a small fraction of items accounts for most occurrences.
            If top 10% of items cover ≥ 60% of occurrences, the Pareto principle holds.
          </p>
        </div>
      )}

    </div>
  );
}
