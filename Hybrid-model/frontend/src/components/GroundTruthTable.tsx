import { useEffect, useState } from 'react';
import { Loader2, AlertCircle, CheckCircle, XCircle } from 'lucide-react';
import { downloadUrl } from '../api/client';

// ── Types ─────────────────────────────────────────────────────────────────────

interface FIMPattern {
  itemset: number[];
  target_support: number;
  actual_support?: number;
}

interface HUIPattern {
  itemset: number[];
  target_utility: number;
  actual_utility?: number;
  mined_utility?: number;
}

interface GroundTruthJson {
  patterns?: FIMPattern[];
  huis?: HUIPattern[];
}

interface SupportAccuracyResult {
  itemset: number[];
  target_support?: number;
  actual_support?: number;
  support_error: number;
  support_accuracy_pass: boolean;
}

interface RecallResult {
  value?: number;
  threshold?: number;
  pass?: boolean;
  num_mined?: number;
  error?: string;
}

interface DecouplingTable {
  cell_a_frequent_hui: number;
  cell_b_rare_hui: number;
  cell_c_frequent_not_hui: number;
  cell_d_rare_not_hui: number;
  pass: boolean;
}

interface Step3 {
  fim_support_accuracy?: {
    results: SupportAccuracyResult[];
    all_pass: boolean;
    num_fail: number;
  };
  fim_patterns?: FIMPattern[];
  fim_recall?: RecallResult;
  huim_huis?: HUIPattern[];
  huim_recall?: RecallResult;
  decoupling_table?: DecouplingTable;
  overall_pass: boolean;
  spmf_available: boolean;
}

interface ValidationJson {
  step3_groundtruth?: Step3;
}

// ── Helpers ───────────────────────────────────────────────────────────────────

async function fetchJson<T>(url: string): Promise<T> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json() as Promise<T>;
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

function DeltaBadge({ target, actual, pass }: { target: number; actual: number; pass?: boolean }) {
  const delta = Math.abs(actual - target);
  const pct = (delta * 100).toFixed(1);
  const color =
    pass === false      ? 'text-red-600 bg-red-50' :
    delta <= 0.05       ? 'text-green-600 bg-green-50' :
    delta <= 0.10       ? 'text-amber-600 bg-amber-50' :
                          'text-red-600 bg-red-50';
  const Icon = delta <= 0.05 ? CheckCircle : XCircle;
  return (
    <span className={`inline-flex items-center gap-1 text-xs px-1.5 py-0.5 rounded font-mono ${color}`}>
      <Icon size={11} />
      ±{pct}%
    </span>
  );
}

// Build a map from itemset key → support_accuracy_pass for quick lookup
function buildAccuracyMap(step3?: Step3): Map<string, boolean> {
  const map = new Map<string, boolean>();
  step3?.fim_support_accuracy?.results.forEach((r) => {
    map.set(r.itemset.slice().sort((a, b) => a - b).join(','), r.support_accuracy_pass);
  });
  return map;
}

// ── Props ─────────────────────────────────────────────────────────────────────

interface Props {
  jobId: string;
  mode: 'fim' | 'huim';
  hasItemNames: boolean;
  hasValidation: boolean;
  hasGroundTruth: boolean;
}

// ── Component ─────────────────────────────────────────────────────────────────

export default function GroundTruthTable({
  jobId,
  mode,
  hasItemNames,
  hasValidation,
  hasGroundTruth,
}: Props) {
  const [data,    setData]    = useState<GroundTruthJson | null>(null);
  const [names,   setNames]   = useState<Record<string, string>>({});
  const [step3,   setStep3]   = useState<Step3 | null>(null);
  const [loading, setLoading] = useState(true);
  const [error,   setError]   = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;

    async function load() {
      try {
        setLoading(true);
        setError(null);
        setData(null);
        setNames({});
        setStep3(null);

        const gtPromise: Promise<GroundTruthJson> = hasGroundTruth
          ? fetchJson<GroundTruthJson>(downloadUrl(jobId, 'groundtruth')).catch(() => ({}))
          : Promise.resolve({});
        const namesPromise: Promise<Record<string, string>> = hasItemNames
          ? fetchJson<Record<string, string>>(downloadUrl(jobId, 'item_names')).catch(() => ({}))
          : Promise.resolve({});
        const validationPromise: Promise<ValidationJson> = hasValidation
          ? fetchJson<ValidationJson>(downloadUrl(jobId, 'validation')).catch(() => ({}))
          : Promise.resolve({});

        const [gt, maybeNames, maybeValidation] = await Promise.all([
          gtPromise,
          namesPromise,
          validationPromise,
        ]);

        if (!cancelled) {
          setData(gt);
          if (maybeNames) setNames(maybeNames);
          if (maybeValidation?.step3_groundtruth) setStep3(maybeValidation.step3_groundtruth);
        }
      } catch (err) {
        if (!cancelled) setError(err instanceof Error ? err.message : 'Failed to load');
      } finally {
        if (!cancelled) setLoading(false);
      }
    }

    load();
    return () => { cancelled = true; };
  }, [jobId, hasGroundTruth, hasItemNames, hasValidation]);

  if (loading) {
    return (
      <div className="flex items-center gap-2 text-slate-500 text-sm py-6 justify-center">
        <Loader2 size={16} className="animate-spin" /> Loading ground-truth…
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

  const resolveItemset = (ids: number[]) =>
    ids.map((id) => names[String(id)] ?? `#${id}`);

  const accuracyMap = buildAccuracyMap(step3 ?? undefined);
  const fimPatterns = data?.patterns ?? step3?.fim_patterns ?? step3?.fim_support_accuracy?.results ?? [];
  const huiPatterns = data?.huis ?? step3?.huim_huis ?? [];

  // ── FIM ──────────────────────────────────────────────────────────────────────
  if (mode === 'fim' && fimPatterns.length > 0) {
    return (
      <div className="space-y-8">

        {/* Pattern table */}
        <section>
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-xs font-bold text-slate-700 uppercase tracking-wide">
              Planted Patterns — Support Accuracy
            </h3>
            {step3 && <PassBadge pass={step3.fim_support_accuracy?.all_pass ?? step3.overall_pass} />}
          </div>

          {step3 && !step3.spmf_available && (
            <p className="text-xs text-amber-600 bg-amber-50 border border-amber-200 rounded-lg px-3 py-2 mb-3">
              SPMF unavailable — Recall skipped; support accuracy computed directly from dataset.
            </p>
          )}

          <div className="overflow-x-auto rounded-lg border border-slate-200">
            <table className="w-full text-sm border-collapse">
              <thead>
                <tr className="bg-slate-50">
                  <th className="text-left px-3 py-2 font-medium text-slate-600 border-b border-slate-200 text-xs">#</th>
                  <th className="text-left px-3 py-2 font-medium text-slate-600 border-b border-slate-200 text-xs">Itemset</th>
                  <th className="text-right px-3 py-2 font-medium text-slate-600 border-b border-slate-200 text-xs">Target</th>
                  <th className="text-right px-3 py-2 font-medium text-slate-600 border-b border-slate-200 text-xs">Actual</th>
                  <th className="text-center px-3 py-2 font-medium text-slate-600 border-b border-slate-200 text-xs">Δ</th>
                  {accuracyMap.size > 0 && (
                    <th className="text-center px-3 py-2 font-medium text-slate-600 border-b border-slate-200 text-xs">Result</th>
                  )}
                </tr>
              </thead>
              <tbody>
                {fimPatterns.map((p, i) => {
                  const items = resolveItemset(p.itemset);
                  const hasActual = p.actual_support !== undefined;
                  const key = p.itemset.slice().sort((a, b) => a - b).join(',');
                  const accPass = accuracyMap.get(key);
                  return (
                    <tr key={i} className={i % 2 === 0 ? 'bg-white' : 'bg-slate-50'}>
                      <td className="px-3 py-2 text-slate-400 text-xs tabular-nums">{i + 1}</td>
                      <td className="px-3 py-2">
                        <div className="flex flex-wrap gap-1">
                          {items.map((item, j) => (
                            <span key={j} className="bg-indigo-50 text-indigo-700 text-xs px-1.5 py-0.5 rounded font-mono">
                              {item}
                            </span>
                          ))}
                        </div>
                      </td>
                      <td className="px-3 py-2 text-right font-mono text-xs tabular-nums text-slate-500">
                        {p.target_support !== undefined ? `${(p.target_support * 100).toFixed(1)}%` : '—'}
                      </td>
                      <td className="px-3 py-2 text-right font-mono text-xs tabular-nums text-slate-800 font-semibold">
                        {hasActual ? `${((p.actual_support ?? 0) * 100).toFixed(1)}%` : '—'}
                      </td>
                      <td className="px-3 py-2 text-center">
                        {hasActual ? (
                          <DeltaBadge
                            target={p.target_support ?? p.actual_support ?? 0}
                            actual={p.actual_support ?? 0}
                            pass={accPass}
                          />
                        ) : '—'}
                      </td>
                      {accuracyMap.size > 0 && (
                        <td className="px-3 py-2 text-center">
                          {accPass !== undefined ? <PassBadge pass={accPass} /> : '—'}
                        </td>
                      )}
                    </tr>
                  );
                })}
              </tbody>
            </table>
            <div className="px-3 py-2 bg-slate-50 border-t border-slate-200 flex gap-4 text-xs text-slate-500">
              <span className="flex items-center gap-1"><CheckCircle size={11} className="text-green-500" /> within ±5%</span>
              <span className="flex items-center gap-1"><XCircle size={11} className="text-amber-500" /> ±5–10%</span>
              <span className="flex items-center gap-1"><XCircle size={11} className="text-red-500" /> &gt; ±10%</span>
            </div>
          </div>
        </section>

        {/* Recall section */}
        {step3?.fim_recall && (() => {
          const recallPass = step3.fim_recall.pass ?? false;
          const supportPass = step3.fim_support_accuracy?.all_pass ?? true;
          const overallPass = recallPass && supportPass;
          return (
            <section>
              <h3 className="text-xs font-bold text-slate-700 uppercase tracking-wide mb-3">
                Step 3 — Recall (FP-Growth)
              </h3>
              {step3.fim_recall.error ? (
                <p className="text-xs text-amber-600 bg-amber-50 border border-amber-200 rounded-lg px-3 py-2">
                  {step3.fim_recall.error}
                </p>
              ) : (
                <div className="flex items-center gap-4">
                  <div className={`rounded-xl border p-3 text-center w-36 ${
                    overallPass ? 'bg-green-50 border-green-200' : 'bg-red-50 border-red-200'
                  }`}>
                    <div className="text-xs font-medium text-slate-500 mb-1">Recall@P</div>
                    <div className="text-2xl font-bold text-slate-800 tabular-nums">
                      {((step3.fim_recall.value ?? 0) * 100).toFixed(0)}%
                    </div>
                    <div className="text-xs text-slate-400 mt-1">
                      threshold ≥ {((step3.fim_recall.threshold ?? 0.8) * 100).toFixed(0)}%
                    </div>
                    <div className="mt-2"><PassBadge pass={overallPass} /></div>
                  </div>
                  <div className="text-xs text-slate-500">
                    <p>{step3.fim_recall.num_mined?.toLocaleString()} frequent itemsets mined</p>
                    <p className="mt-1 text-slate-400">Recall = planted patterns found ÷ total planted</p>
                    {recallPass && !supportPass && (
                      <p className="mt-1 text-red-500">
                        All planted patterns were found, but {step3.fim_support_accuracy?.num_fail} pattern(s) deviated from target support — Step 3 fails.
                      </p>
                    )}
                  </div>
                </div>
              )}
            </section>
          );
        })()}
      </div>
    );
  }

  // ── HUIM ─────────────────────────────────────────────────────────────────────
  if (mode === 'huim' && huiPatterns.length > 0) {
    return (
      <div className="space-y-8">

        {/* HUI pattern table */}
        <section>
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-xs font-bold text-slate-700 uppercase tracking-wide">
              Planted HUIs — Utility Accuracy
            </h3>
            {step3 && <PassBadge pass={step3.overall_pass} />}
          </div>

          {step3 && !step3.spmf_available && (
            <p className="text-xs text-amber-600 bg-amber-50 border border-amber-200 rounded-lg px-3 py-2 mb-3">
              SPMF unavailable — Recall skipped; utility values computed directly from dataset.
            </p>
          )}

          <div className="overflow-x-auto rounded-lg border border-slate-200">
            <table className="w-full text-sm border-collapse">
              <thead>
                <tr className="bg-slate-50">
                  <th className="text-left px-3 py-2 font-medium text-slate-600 border-b border-slate-200 text-xs">#</th>
                  <th className="text-left px-3 py-2 font-medium text-slate-600 border-b border-slate-200 text-xs">Itemset</th>
                  <th className="text-right px-3 py-2 font-medium text-slate-600 border-b border-slate-200 text-xs">Target Utility</th>
                  <th className="text-right px-3 py-2 font-medium text-slate-600 border-b border-slate-200 text-xs">Actual Utility</th>
                </tr>
              </thead>
              <tbody>
                {huiPatterns.map((p, i) => {
                  const items = resolveItemset(p.itemset);
                  const actualUtility = p.actual_utility ?? p.mined_utility;
                  return (
                    <tr key={i} className={i % 2 === 0 ? 'bg-white' : 'bg-slate-50'}>
                      <td className="px-3 py-2 text-slate-400 text-xs tabular-nums">{i + 1}</td>
                      <td className="px-3 py-2">
                        <div className="flex flex-wrap gap-1">
                          {items.map((item, j) => (
                            <span key={j} className="bg-violet-50 text-violet-700 text-xs px-1.5 py-0.5 rounded font-mono">
                              {item}
                            </span>
                          ))}
                        </div>
                      </td>
                      <td className="px-3 py-2 text-right font-mono text-xs tabular-nums text-slate-500">
                        {p.target_utility.toLocaleString()}
                      </td>
                      <td className="px-3 py-2 text-right font-mono text-xs tabular-nums text-slate-800 font-semibold">
                        {actualUtility !== undefined ? actualUtility.toLocaleString() : '—'}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>

        {/* HUIM Recall */}
        {step3?.huim_recall && (
          <section>
            <h3 className="text-xs font-bold text-slate-700 uppercase tracking-wide mb-3">
              Step 3 — Recall (HUI-Miner)
            </h3>
            {step3.huim_recall.error ? (
              <p className="text-xs text-amber-600 bg-amber-50 border border-amber-200 rounded-lg px-3 py-2">
                {step3.huim_recall.error}
              </p>
            ) : (
              <div className="flex items-center gap-4">
                <div className={`rounded-xl border p-3 text-center w-36 ${
                  step3.huim_recall.pass ? 'bg-green-50 border-green-200' : 'bg-red-50 border-red-200'
                }`}>
                  <div className="text-xs font-medium text-slate-500 mb-1">Recall@P</div>
                  <div className="text-2xl font-bold text-slate-800 tabular-nums">
                    {((step3.huim_recall.value ?? 0) * 100).toFixed(0)}%
                  </div>
                  <div className="text-xs text-slate-400 mt-1">
                    threshold ≥ {((step3.huim_recall.threshold ?? 0.8) * 100).toFixed(0)}%
                  </div>
                  <div className="mt-2"><PassBadge pass={step3.huim_recall.pass ?? false} /></div>
                </div>
                <div className="text-xs text-slate-500">
                  <p>{step3.huim_recall.num_mined?.toLocaleString()} HUIs mined</p>
                  <p className="mt-1 text-slate-400">Planted HUIs found ÷ total planted HUIs</p>
                </div>
              </div>
            )}
          </section>
        )}

        {/* Decoupling table */}
        {step3?.decoupling_table && (
          <section>
            <div className="flex items-center justify-between mb-3">
              <h3 className="text-xs font-bold text-slate-700 uppercase tracking-wide">
                Frequency–Utility Decoupling Table
              </h3>
              <PassBadge pass={step3.decoupling_table.pass} />
            </div>

            <div className="grid grid-cols-3 text-center text-xs rounded-lg overflow-hidden border border-slate-200">
              <div className="bg-slate-100 p-2 font-semibold border-b border-r border-slate-200" />
              <div className="bg-slate-100 p-2 font-semibold border-b border-r border-slate-200">Frequent (≥&nbsp;θ)</div>
              <div className="bg-slate-100 p-2 font-semibold border-b border-slate-200">Not frequent (&lt;&nbsp;θ)</div>

              <div className="bg-slate-50 p-2 font-semibold border-r border-b border-slate-200 flex items-center justify-center">HUI (≥&nbsp;δ)</div>
              <div className="p-3 border-r border-b border-slate-200 bg-indigo-50">
                <div className="text-2xl font-bold text-indigo-700">{step3.decoupling_table.cell_a_frequent_hui}</div>
                <div className="text-slate-500 mt-0.5">Cell A</div>
              </div>
              <div className={`p-3 border-b border-slate-200 ${step3.decoupling_table.cell_b_rare_hui > 0 ? 'bg-green-50' : 'bg-red-50'}`}>
                <div className={`text-2xl font-bold ${step3.decoupling_table.cell_b_rare_hui > 0 ? 'text-green-700' : 'text-red-600'}`}>
                  {step3.decoupling_table.cell_b_rare_hui}
                </div>
                <div className="text-slate-500 mt-0.5">Cell B ★</div>
                <div className="text-slate-400 text-xs mt-0.5">rare but profitable</div>
              </div>

              <div className="bg-slate-50 p-2 font-semibold border-r border-slate-200 flex items-center justify-center">Not HUI (&lt;&nbsp;δ)</div>
              <div className={`p-3 border-r border-slate-200 ${step3.decoupling_table.cell_c_frequent_not_hui > 0 ? 'bg-green-50' : 'bg-red-50'}`}>
                <div className={`text-2xl font-bold ${step3.decoupling_table.cell_c_frequent_not_hui > 0 ? 'text-green-700' : 'text-red-600'}`}>
                  {step3.decoupling_table.cell_c_frequent_not_hui}
                </div>
                <div className="text-slate-500 mt-0.5">Cell C ★</div>
                <div className="text-slate-400 text-xs mt-0.5">frequent but cheap</div>
              </div>
              <div className="p-3 bg-slate-50">
                <div className="text-2xl font-bold text-slate-500">{step3.decoupling_table.cell_d_rare_not_hui}</div>
                <div className="text-slate-400 mt-0.5">Cell D</div>
              </div>
            </div>

            <p className="text-xs text-slate-400 mt-2">
              ★ Cell B (rare but profitable) and Cell C (frequent but cheap) must both be
              non-zero for a well-designed HUIM dataset.
            </p>
          </section>
        )}
      </div>
    );
  }

  return (
    <p className="text-sm text-slate-400 py-4 text-center">No ground-truth patterns found.</p>
  );
}
