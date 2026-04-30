import { useState } from 'react';
import { Download, BarChart2, Table2, TrendingUp, Target, ShieldCheck, FlaskConical } from 'lucide-react';
import { downloadUrl } from '../api/client';
import type { JobResult } from '../types/api';
import DatasetPreview from './DatasetPreview';
import ChartsPanel from './ChartsPanel';
import GroundTruthTable from './GroundTruthTable';
import ValidationPanel from './ValidationPanel';
import OFATPanel from './OFATPanel';

interface Props {
  jobId: string;
  result: JobResult;
  mode: 'fim' | 'huim';
}

// Human-readable labels for statistics keys
const STAT_LABELS: Record<string, string> = {
  num_transactions:       'Transactions',
  num_items:              'Distinct Items',
  avg_length:             'Avg Length',
  actual_density:         'Density',
  target_density:         'Target Density',
  num_frequent_patterns:  'Frequent Patterns',
  num_high_utility_itemsets: 'High-Utility Itemsets',
  recall:                 'Recall',
  precision:              'Precision',
  total_utility:          'Total Utility',
  validation_step1_pass:  'Step 1 Pass',
  validation_step2_pass:  'Step 2 Pass',
};

// Hide internal validation flags from the overview cards
const STAT_HIDDEN = new Set([
  'validation_step1_pass',
  'validation_step2_pass',
  'validation_step3_pass',
  'validation_step4_pass',
]);

// Human-readable labels and extensions for file keys
const FILE_META: Record<string, { label: string; ext: string }> = {
  dataset:     { label: 'Dataset',      ext: '.dat'  },
  groundtruth: { label: 'Ground Truth', ext: '.json' },
  item_names:  { label: 'Item Names',   ext: '.json' },
  metadata:    { label: 'Metadata',     ext: '.json' },
  profits:     { label: 'Profit Table', ext: '.txt'  },
  decoupling:  { label: 'Decoupling',   ext: '.json' },
  validation:  { label: 'Validation Report', ext: '.json' },
};

function formatValue(key: string, val: number | string): string {
  if (typeof val === 'number') {
    if (['actual_density', 'target_density', 'recall', 'precision'].includes(key))
      return val.toFixed(4);
    if (key === 'avg_length') return val.toFixed(2);
    return Number.isInteger(val) ? val.toString() : val.toFixed(3);
  }
  return String(val);
}

type Tab = 'overview' | 'validation' | 'preview' | 'charts' | 'groundtruth' | 'ofat' | 'files';

interface TabDef { id: Tab; label: string; icon: React.ReactNode }

const ALL_TABS: TabDef[] = [
  { id: 'overview',    label: 'Overview',    icon: <BarChart2 size={12} />      },
  { id: 'validation',  label: 'Validation',  icon: <ShieldCheck size={12} />    },
  { id: 'preview',     label: 'Dataset',     icon: <Table2 size={12} />         },
  { id: 'charts',      label: 'Charts',      icon: <TrendingUp size={12} />     },
  { id: 'groundtruth', label: 'Ground Truth',icon: <Target size={12} />         },
  { id: 'ofat',        label: 'OFAT',        icon: <FlaskConical size={12} />   },
  { id: 'files',       label: 'Files',       icon: <Download size={12} />       },
];

// Small coloured dot for validation pass/fail in the tab label
function ValidationDot({ pass }: { pass: boolean | null }) {
  if (pass === null) return null;
  return (
    <span
      className={`ml-1 inline-block w-1.5 h-1.5 rounded-full ${pass ? 'bg-green-500' : 'bg-red-500'}`}
    />
  );
}

export default function ResultsPanel({ jobId, result, mode }: Props) {
  const [tab, setTab] = useState<Tab>('overview');
  const { statistics, files } = result;

  const hasItemNames   = 'item_names'  in files;
  const hasGroundTruth = 'groundtruth' in files;
  const hasValidation  = 'validation'  in files;
  const canShowGroundTruth = hasGroundTruth || hasValidation;

  // Overall validation pass: steps 1–3 must pass (1 = pass, 0 = fail)
  const step1Pass = statistics['validation_step1_pass'];
  const step2Pass = statistics['validation_step2_pass'];
  const step3Pass = statistics['validation_step3_pass'];
  const bothPass =
    step1Pass !== undefined && step2Pass !== undefined
      ? Boolean(step1Pass) && Boolean(step2Pass) && (step3Pass === undefined || Boolean(step3Pass))
      : null;

  const visibleTabs = ALL_TABS.filter((t) => {
    if (t.id === 'groundtruth') return canShowGroundTruth;
    if (t.id === 'validation')  return hasValidation;
    return true;
  });


  return (
    <div className="mt-5">
      {/* Tab bar */}
      <div className="flex border-b border-slate-200 mb-4">
        {visibleTabs.map((t) => (
          <button
            key={t.id}
            onClick={() => setTab(t.id)}
            className={`flex items-center gap-1 px-2 py-2 text-xs font-medium whitespace-nowrap transition-colors border-b-2 -mb-px ${
              tab === t.id
                ? 'border-indigo-500 text-indigo-600'
                : 'border-transparent text-slate-500 hover:text-slate-700'
            }`}
          >
            {t.icon}
            {t.label}
            {t.id === 'validation' && <ValidationDot pass={bothPass} />}
          </button>
        ))}
      </div>

      {/* ── Overview ─────────────────────────────────────────────────────── */}
      {tab === 'overview' && (
        <div className="grid grid-cols-2 sm:grid-cols-3 gap-3">
          {Object.entries(statistics)
            .filter(([key]) => !STAT_HIDDEN.has(key))
            .map(([key, val]) => (
              <div
                key={key}
                className="bg-indigo-50 border border-indigo-100 rounded-xl p-3 text-center"
              >
                <div className="text-xs text-indigo-400 mb-1 font-medium uppercase tracking-wide">
                  {STAT_LABELS[key] ?? key.replace(/_/g, ' ')}
                </div>
                <div className="text-xl font-bold text-indigo-800 tabular-nums">
                  {formatValue(key, val as number | string)}
                </div>
              </div>
            ))}

          {/* Validation summary card */}
          {hasValidation && bothPass !== null && (
            <div
              className={`border rounded-xl p-3 text-center ${
                bothPass
                  ? 'bg-green-50 border-green-200'
                  : 'bg-red-50 border-red-200'
              }`}
            >
              <div className="text-xs font-medium uppercase tracking-wide mb-1 text-slate-500">
                Validation
              </div>
              <div className={`text-xl font-bold ${bothPass ? 'text-green-700' : 'text-red-700'}`}>
                {bothPass ? 'PASS' : 'FAIL'}
              </div>
              <button
                onClick={() => setTab('validation')}
                className="text-xs text-indigo-500 hover:underline mt-1 block w-full"
              >
                See details →
              </button>
            </div>
          )}
        </div>
      )}

      {/* ── Validation ───────────────────────────────────────────────────── */}
      {tab === 'validation' && (
        <ValidationPanel jobId={jobId} hasValidation={hasValidation} mode={mode} />
      )}

      {/* ── Dataset preview ──────────────────────────────────────────────── */}
      {tab === 'preview' && (
        <DatasetPreview jobId={jobId} hasItemNames={hasItemNames} />
      )}

      {/* ── Charts ───────────────────────────────────────────────────────── */}
      {tab === 'charts' && (
        <ChartsPanel jobId={jobId} hasItemNames={hasItemNames} />
      )}

      {/* ── Ground Truth ─────────────────────────────────────────────────── */}
      {tab === 'groundtruth' && canShowGroundTruth && (
        <GroundTruthTable
          jobId={jobId}
          mode={mode}
          hasItemNames={hasItemNames}
          hasValidation={hasValidation}
          hasGroundTruth={hasGroundTruth}
        />
      )}

      {/* ── OFAT ─────────────────────────────────────────────────────────── */}
      {tab === 'ofat' && (
        <OFATPanel jobId={jobId} mode={mode} />
      )}

      {/* ── Files ────────────────────────────────────────────────────────── */}
      {tab === 'files' && (
        <div className="space-y-2">
          {Object.entries(files).map(([key, filename]) => {
            const meta = FILE_META[key] ?? { label: key, ext: '' };
            return (
              <a
                key={key}
                href={downloadUrl(jobId, key)}
                download={filename}
                className="flex items-center justify-between px-4 py-3 bg-white border border-slate-200 rounded-xl text-sm text-slate-700 hover:bg-indigo-50 hover:border-indigo-300 hover:text-indigo-700 transition-colors group"
              >
                <div className="flex items-center gap-3">
                  <span className="font-mono text-xs bg-slate-100 group-hover:bg-indigo-100 px-2 py-0.5 rounded text-slate-500 group-hover:text-indigo-500 transition-colors">
                    {meta.ext}
                  </span>
                  <span className="font-medium">{meta.label}</span>
                  <span className="text-xs text-slate-400 font-mono">{filename}</span>
                </div>
                <Download size={14} className="text-slate-400 group-hover:text-indigo-500 transition-colors" />
              </a>
            );
          })}
        </div>
      )}
    </div>
  );
}
