import { useState, useMemo, useEffect } from 'react';
import { Play, Plus, Trash2, ChevronDown, ChevronUp, Info, AlertTriangle } from 'lucide-react';
import { submitGenerate } from '../api/client';
import type {
  GenerateRequest,
  GroundTruthPattern,
  GroundTruthHUI,
} from '../types/api';
import { DEFAULT_FIM_REQUEST, DEFAULT_HUIM_REQUEST } from '../types/api';

interface Props {
  onJobCreated: (jobId: string, mode: 'fim' | 'huim') => void;
}

// ── Small helper components ──────────────────────────────────────────────────

function Label({ children, hint }: { children: React.ReactNode; hint?: string }) {
  return (
    <label className="flex items-center gap-1 text-xs font-medium text-slate-600 mb-1">
      {children}
      {hint && (
        <span title={hint} className="cursor-help text-slate-400">
          <Info size={11} />
        </span>
      )}
    </label>
  );
}

function Field({ children }: { children: React.ReactNode }) {
  return <div className="flex flex-col">{children}</div>;
}

function NumberInput({
  value,
  onChange,
  min,
  max,
  step = 1,
}: {
  value: number;
  onChange: (v: number) => void;
  min?: number;
  max?: number;
  step?: number;
}) {
  return (
    <input
      type="number"
      value={value}
      min={min}
      max={max}
      step={step}
      onChange={(e) => onChange(Number(e.target.value))}
      className="w-full border border-slate-200 rounded-lg px-3 py-1.5 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-300"
    />
  );
}

function Select({
  value,
  onChange,
  options,
}: {
  value: string;
  onChange: (v: string) => void;
  options: { value: string; label: string }[];
}) {
  return (
    <select
      value={value}
      onChange={(e) => onChange(e.target.value)}
      className="w-full border border-slate-200 rounded-lg px-3 py-1.5 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-300 bg-white"
    >
      {options.map((o) => (
        <option key={o.value} value={o.value}>
          {o.label}
        </option>
      ))}
    </select>
  );
}

function Toggle({
  label,
  value,
  onChange,
}: {
  label: string;
  value: boolean;
  onChange: (v: boolean) => void;
}) {
  return (
    <label className="flex items-center gap-2 cursor-pointer">
      <div className="relative">
        <input
          type="checkbox"
          checked={value}
          onChange={(e) => onChange(e.target.checked)}
          className="sr-only"
        />
        <div
          className={`w-9 h-5 rounded-full transition-colors ${value ? 'bg-indigo-500' : 'bg-slate-300'}`}
        />
        <div
          className={`absolute top-0.5 left-0.5 w-4 h-4 rounded-full bg-white shadow transition-transform ${
            value ? 'translate-x-4' : 'translate-x-0'
          }`}
        />
      </div>
      <span className="text-xs text-slate-600">{label}</span>
    </label>
  );
}

function Section({
  title,
  children,
  collapsible = false,
}: {
  title: string;
  children: React.ReactNode;
  collapsible?: boolean;
}) {
  const [open, setOpen] = useState(true);
  return (
    <div className="border border-slate-200 rounded-xl overflow-hidden">
      <button
        type="button"
        onClick={() => collapsible && setOpen((o) => !o)}
        className={`w-full flex items-center justify-between px-4 py-2.5 bg-slate-50 text-sm font-semibold text-slate-700 ${
          collapsible ? 'cursor-pointer hover:bg-slate-100' : 'cursor-default'
        }`}
      >
        {title}
        {collapsible && (open ? <ChevronUp size={14} /> : <ChevronDown size={14} />)}
      </button>
      {open && <div className="p-4 grid grid-cols-2 gap-3">{children}</div>}
    </div>
  );
}

// ── Ground-truth editors ─────────────────────────────────────────────────────

function ItemsetInput({
  value,
  onChange,
  className = 'flex-1 border border-slate-200 rounded-lg px-3 py-1.5 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-300',
}: {
  value: number[];
  onChange: (v: number[]) => void;
  className?: string;
}) {
  const [raw, setRaw] = useState(() => value.join(','));

  useEffect(() => {
    setRaw(value.join(','));
  }, [value.join(',')]); // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <input
      type="text"
      placeholder="itemset (e.g. 0,1,2)"
      value={raw}
      onChange={(e) => {
        setRaw(e.target.value);
        const parsed = e.target.value
          .split(',')
          .map((s) => parseInt(s.trim(), 10))
          .filter((n) => !isNaN(n));
        onChange(parsed);
      }}
      className={className}
    />
  );
}

function FIMGroundTruth({
  items,
  onChange,
}: {
  items: GroundTruthPattern[];
  onChange: (items: GroundTruthPattern[]) => void;
}) {
  const add = () =>
    onChange([...items, { itemset: [0], target_support: 0.05 }]);
  const remove = (i: number) => onChange(items.filter((_, idx) => idx !== i));
  const update = (i: number, patch: Partial<GroundTruthPattern>) =>
    onChange(items.map((it, idx) => (idx === i ? { ...it, ...patch } : it)));

  return (
    <div className="col-span-2 space-y-2">
      {items.map((p, i) => (
        <div key={i} className="flex gap-2 items-center">
          <ItemsetInput
            value={p.itemset}
            onChange={(v) => update(i, { itemset: v })}
          />
          <input
            type="number"
            placeholder="support"
            min={0.001}
            max={1}
            step="any"
            value={p.target_support}
            onChange={(e) => update(i, { target_support: Number(e.target.value) })}
            className="w-24 border border-slate-200 rounded-lg px-3 py-1.5 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-300"
          />
          <button type="button" onClick={() => remove(i)} className="text-red-400 hover:text-red-600">
            <Trash2 size={14} />
          </button>
        </div>
      ))}
      <button
        type="button"
        onClick={add}
        className="flex items-center gap-1 text-xs text-indigo-600 hover:text-indigo-800"
      >
        <Plus size={13} /> Add pattern
      </button>
    </div>
  );
}

function HUIMGroundTruth({
  patterns,
  huis,
  minUtility,
  onChange,
}: {
  patterns: GroundTruthPattern[];
  huis: GroundTruthHUI[];
  minUtility: number;
  onChange: (patterns: GroundTruthPattern[], huis: GroundTruthHUI[]) => void;
}) {
  const defaultUtility = Math.max(minUtility, Math.round(minUtility * 1.5));
  const rows = Array.from({ length: Math.max(patterns.length, huis.length) }, (_, i) => ({
    itemset: huis[i]?.itemset ?? patterns[i]?.itemset ?? [0],
    target_support: patterns[i]?.target_support ?? 0.05,
    target_utility: Math.max(huis[i]?.target_utility ?? defaultUtility, minUtility),
  }));

  const add = () =>
    onChange(
      [...patterns, { itemset: [0], target_support: 0.05 }],
      [...huis, { itemset: [0], target_utility: defaultUtility }]
    );
  const remove = (i: number) =>
    onChange(
      patterns.filter((_, idx) => idx !== i),
      huis.filter((_, idx) => idx !== i)
    );
  const update = (
    i: number,
    patch: Partial<GroundTruthPattern & GroundTruthHUI>
  ) => {
    const nextPatterns = rows.map((row, idx) => ({
      itemset: idx === i && patch.itemset ? patch.itemset : row.itemset,
      target_support: idx === i && patch.target_support !== undefined
        ? patch.target_support
        : row.target_support,
    }));
    const nextHuis = rows.map((row, idx) => ({
      itemset: idx === i && patch.itemset ? patch.itemset : row.itemset,
      target_utility: idx === i && patch.target_utility !== undefined
        ? patch.target_utility
        : row.target_utility,
    }));
    onChange(nextPatterns, nextHuis);
  };

  return (
    <div className="col-span-2 space-y-2">
      {rows.map((p, i) => (
        <div
          key={i}
          className="grid max-w-full grid-cols-[minmax(0,1fr)_minmax(0,5.5rem)] gap-2 sm:grid-cols-[minmax(0,1fr)_minmax(0,5.5rem)_minmax(0,6.5rem)_1.5rem] sm:items-center"
        >
          <ItemsetInput
            value={p.itemset}
            onChange={(v) => update(i, { itemset: v })}
            className="w-full min-w-0 border border-slate-200 rounded-lg px-3 py-1.5 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-300"
          />
          <input
            type="number"
            placeholder="support"
            min={0.001}
            max={1}
            step="any"
            value={p.target_support}
            onChange={(e) => update(i, { target_support: Number(e.target.value) })}
            className="w-full min-w-0 border border-slate-200 rounded-lg px-2 py-1.5 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-300"
          />
          <input
            type="number"
            placeholder="utility"
            min={minUtility}
            value={p.target_utility}
            onChange={(e) =>
              update(i, { target_utility: Math.max(minUtility, Number(e.target.value)) })
            }
            className="w-full min-w-0 border border-slate-200 rounded-lg px-2 py-1.5 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-300"
          />
          <button
            type="button"
            onClick={() => remove(i)}
            className="justify-self-start text-red-400 hover:text-red-600 sm:justify-self-center"
          >
            <Trash2 size={14} />
          </button>
        </div>
      ))}
      <button
        type="button"
        onClick={add}
        className="flex items-center gap-1 text-xs text-indigo-600 hover:text-indigo-800"
      >
        <Plus size={13} /> Add HUI
      </button>
    </div>
  );
}

function RecommendationCard({
  title,
  lower,
  upper,
  value,
  onApplyRecommended,
}: {
  title: string;
  lower: number;
  upper: number;
  value: number;
  onApplyRecommended: () => void;
}) {
  const roundedLower = Math.round(lower);
  const roundedUpper = Math.round(upper);
  const tooLow = value < roundedLower;
  return (
    <div className="col-span-2 rounded-lg border border-slate-200 bg-slate-50 p-3 space-y-2">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-medium text-slate-600">{title}</span>
        <span className="text-[11px] text-slate-400">based on current params</span>
      </div>
      <div className="flex items-center justify-between gap-3 text-sm">
        <div>
          <span className="text-slate-500">Recommended range: </span>
          <span className="font-semibold text-slate-700">{roundedLower.toLocaleString()} - {roundedUpper.toLocaleString()}</span>
        </div>
        <div className="flex gap-2">
          <button
            type="button"
            onClick={onApplyRecommended}
            className="rounded-md border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-600 hover:border-indigo-300 hover:text-indigo-700"
          >
            Use recommended
          </button>
        </div>
      </div>
      {tooLow && (
        <div className="text-xs text-amber-700 bg-amber-50 border border-amber-200 rounded-md px-2.5 py-2">
          Current min utility ({Math.round(value).toLocaleString()}) is below the recommended lower bound.
          Validation may explode in runtime or disk usage.
        </div>
      )}
    </div>
  );
}

// ── Main form ─────────────────────────────────────────────────────────────────

export default function GeneratorForm({ onJobCreated }: Props) {
  const [form, setForm] = useState<GenerateRequest>({ ...DEFAULT_FIM_REQUEST });
  const [datasetName, setDatasetName] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const set = <K extends keyof GenerateRequest>(key: K, value: GenerateRequest[K]) =>
    setForm((f) => ({ ...f, [key]: value }));

  const setLlm = <K extends keyof GenerateRequest['llm']>(
    key: K,
    value: GenerateRequest['llm'][K]
  ) => setForm((f) => ({ ...f, llm: { ...f.llm, [key]: value } }));

  const setLlmApi = <K extends 'api_key' | 'base_url' | 'model'>(
    key: K,
    value: string
  ) => {
    setForm((f) => {
      const next = { ...(f.llm_api ?? {}), [key]: value };
      const hasAny = Object.values(next).some(
        (v) => typeof v === 'string' && v.trim() !== ''
      );
      return { ...f, llm_api: hasAny ? next : null };
    });
  };

  const setStat = <K extends keyof GenerateRequest['statistical']>(
    key: K,
    value: GenerateRequest['statistical'][K]
  ) => setForm((f) => ({ ...f, statistical: { ...f.statistical, [key]: value } }));

  const setHuim = <K extends keyof NonNullable<GenerateRequest['huim']>>(
    key: K,
    value: NonNullable<GenerateRequest['huim']>[K]
  ) =>
    setForm((f) => ({
      ...f,
      huim: f.huim ? { ...f.huim, [key]: value } : null,
    }));

  const setHuimMinUtility = (value: number) => {
    const minUtility = Math.max(1, Math.round(value));
    setForm((f) => ({
      ...f,
      huim: f.huim
        ? {
            ...f.huim,
            min_utility_threshold: minUtility,
            ground_truth_huis: f.huim.ground_truth_huis.map((hui) => ({
              ...hui,
              target_utility: Math.max(hui.target_utility, minUtility),
            })),
          }
        : null,
    }));
  };

  const normalizeHuimRequest = (request: GenerateRequest): GenerateRequest => {
    if (request.mode !== 'huim' || !request.huim) {
      return request;
    }

    const minUtility = request.huim.min_utility_threshold;
    return {
      ...request,
      huim: {
        ...request.huim,
        ground_truth_huis: request.huim.ground_truth_huis.map((hui) => ({
          ...hui,
          target_utility: Math.max(hui.target_utility, minUtility),
        })),
      },
    };
  };

  const recommendHuimMinUtility = () => {
    const huim = form.huim;
    if (!huim) {
      return { lower: 0, upper: 0 };
    }

    const avgProfit = (huim.profit_range[0] + huim.profit_range[1]) / 2;
    const avgQuantity = (huim.quantity_range[0] + huim.quantity_range[1]) / 2;
    const estimatedTotalUtility =
      form.num_transactions * form.avg_length * avgProfit * avgQuantity;

    const decoupleFactor = 1 + huim.decouple_ratio * 0.8;
    const quantityFactor = 1 + Math.max(0, huim.quantity_range[1] - 5) * 0.03;
    const lower = Math.max(
      5000,
      estimatedTotalUtility * 0.0125 * decoupleFactor * quantityFactor
    );
    const upper = Math.max(
      lower + 5000,
      estimatedTotalUtility * 0.035 * decoupleFactor * quantityFactor
    );

    return { lower, upper };
  };

  function switchMode(mode: 'fim' | 'huim') {
    setForm(mode === 'fim' ? { ...DEFAULT_FIM_REQUEST } : { ...DEFAULT_HUIM_REQUEST });
  }

  const isHuim = form.mode === 'huim';
  const huimRecommendation = recommendHuimMinUtility();

  // ── Cross-field parameter warnings ──────────────────────────────────────────
  const warnings = useMemo(() => {
    const msgs: string[] = [];

    // 1. density = avg_length / num_items  must be consistent
    const impliedDensity = form.avg_length / form.num_items;
    const densityErr = Math.abs(impliedDensity - form.density) / form.density;
    if (densityErr > 0.05) {
      const effectiveAvgLen = (form.density * form.num_items).toFixed(2);
      msgs.push(
        `avg_length / num_items = ${form.avg_length} / ${form.num_items} = ${impliedDensity.toFixed(4)}, ` +
        `but density is set to ${form.density}. ` +
        `The generator will use density as primary, resulting in effective avg_length ≈ ${effectiveAvgLen}.`
      );
    }

    // 2. avg_length must be strictly less than num_items
    if (form.avg_length >= form.num_items) {
      msgs.push(
        `avg_length (${form.avg_length}) must be less than num_items (${form.num_items}).`
      );
    }

    // 3. FIM: total pattern support must not exceed (1 - noise_ratio)
    if (!isHuim && form.groundtruth.length > 0) {
      const totalSupport = form.groundtruth.reduce((s, p) => s + p.target_support, 0);
      const available = 1 - form.noise_ratio;
      if (totalSupport > available) {
        msgs.push(
          `Total pattern support (${totalSupport.toFixed(3)}) exceeds available transactions ` +
          `(1 − noise_ratio = ${available.toFixed(3)}). Reduce support values or noise_ratio.`
        );
      }
    }

    if (isHuim && form.huim) {
      const lowerBound = Math.round(huimRecommendation.lower);
      if (form.huim.min_utility_threshold < lowerBound) {
        msgs.push(
          `min_utility_threshold (${form.huim.min_utility_threshold.toLocaleString()}) is below the recommended lower bound (${lowerBound.toLocaleString()}).`
        );
      }
    }

    return msgs;
  }, [form.avg_length, form.num_items, form.density, form.noise_ratio, form.groundtruth, form.huim, isHuim, huimRecommendation]);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    setError(null);
    setSubmitting(true);
    try {
      const normalizedForm = normalizeHuimRequest(form);
      const payload = datasetName.trim()
        ? { ...normalizedForm, dataset_name: datasetName.trim() }
        : normalizedForm;
      const { job_id } = await submitGenerate(payload);
      onJobCreated(job_id, form.mode);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unknown error');
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <form onSubmit={handleSubmit} className="space-y-4">
      {/* Mode selector */}
      <div className="flex rounded-xl overflow-hidden border border-slate-200 text-sm font-medium">
        {(['fim', 'huim'] as const).map((m) => (
          <button
            key={m}
            type="button"
            onClick={() => switchMode(m)}
            className={`flex-1 py-2 transition-colors ${
              form.mode === m
                ? 'bg-indigo-600 text-white'
                : 'bg-white text-slate-600 hover:bg-slate-50'
            }`}
          >
            {m.toUpperCase()}
          </button>
        ))}
      </div>

      {/* Dataset name */}
      <div className="flex flex-col">
        <label className="text-xs font-medium text-slate-600 mb-1">Dataset Name <span className="text-slate-400 font-normal">(optional)</span></label>
        <input
          type="text"
          placeholder="e.g. grocery_500t_200i"
          value={datasetName}
          onChange={(e) => setDatasetName(e.target.value)}
          className="w-full border border-slate-200 rounded-lg px-3 py-1.5 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-300"
        />
      </div>

      {/* Dataset parameters */}
      <Section title="Dataset Parameters">
        <Field>
          <Label hint="Number of transactions to generate">Transactions</Label>
          <NumberInput value={form.num_transactions} min={100} max={100000} onChange={(v) => set('num_transactions', v)} />
        </Field>
        <Field>
          <Label hint="Size of the item vocabulary">Items</Label>
          <NumberInput value={form.num_items} min={20} max={5000} onChange={(v) => set('num_items', v)} />
        </Field>
        <Field>
          <Label hint="Average number of items per transaction">Avg Length</Label>
          <NumberInput value={form.avg_length} min={2} max={30} step={0.5} onChange={(v) => set('avg_length', v)} />
        </Field>
        <Field>
          <Label hint="Target density (avg_length / num_items)">Density</Label>
          <NumberInput value={form.density} min={0.001} max={0.4} step={0.001} onChange={(v) => set('density', v)} />
        </Field>
        <Field>
          <Label hint="Fraction of noise (random) items per transaction">Noise Ratio</Label>
          <NumberInput value={form.noise_ratio} min={0} max={1} step={0.01} onChange={(v) => set('noise_ratio', v)} />
        </Field>
        <Field>
          <Label hint="Overlap between embedded patterns">Pattern Overlap</Label>
          <NumberInput value={form.pattern_overlap} min={0} max={1} step={0.01} onChange={(v) => set('pattern_overlap', v)} />
        </Field>
      </Section>

      {/* Statistical model */}
      <Section title="Statistical Model" collapsible>
        <Field>
          <Label hint="Exponent for item popularity power-law">Power-law α</Label>
          <NumberInput value={form.statistical.powerlaw_alpha} min={1} max={4} step={0.1} onChange={(v) => setStat('powerlaw_alpha', v)} />
        </Field>
        <Field>
          <Label>Length Distribution</Label>
          <Select
            value={form.statistical.length_distribution}
            onChange={(v) => setStat('length_distribution', v as GenerateRequest['statistical']['length_distribution'])}
            options={[
              { value: 'negative_binomial', label: 'Negative Binomial' },
              { value: 'geometric', label: 'Geometric' },
              { value: 'uniform', label: 'Uniform' },
              { value: 'power_law', label: 'Power Law' },
            ]}
          />
        </Field>
        <Field>
          <Label hint="Set to null for random seed">Random Seed</Label>
          <input
            type="number"
            value={form.statistical.random_seed ?? ''}
            placeholder="random"
            onChange={(e) =>
              setStat('random_seed', e.target.value === '' ? null : Number(e.target.value))
            }
            className="w-full border border-slate-200 rounded-lg px-3 py-1.5 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-300"
          />
        </Field>
        <div />
      </Section>

      {/* LLM settings */}
      <Section title="LLM Settings" collapsible>
        <Field>
          <Label>Provider</Label>
          <Select
            value={form.llm.provider}
            onChange={(v) => setLlm('provider', v as GenerateRequest['llm']['provider'])}
            options={[
              { value: 'deepseek', label: 'DeepSeek' },
              { value: 'openai', label: 'OpenAI' },
              { value: 'gemini', label: 'Gemini' },
            ]}
          />
        </Field>
        <Field>
          <Label hint="Domain for item name generation">Domain</Label>
          <input
            type="text"
            value={form.llm.domain}
            onChange={(e) => setLlm('domain', e.target.value)}
            className="w-full border border-slate-200 rounded-lg px-3 py-1.5 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-300"
          />
        </Field>
        <Field>
          <Label hint="Optional. Leave empty to use backend local keys">Custom API Key</Label>
          <input
            type="password"
            placeholder="Optional: override api_keys.yaml"
            value={form.llm_api?.api_key ?? ''}
            onChange={(e) => setLlmApi('api_key', e.target.value)}
            className="w-full border border-slate-200 rounded-lg px-3 py-1.5 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-300"
          />
        </Field>
        <Field>
          <Label hint="Optional. Useful for OpenAI-compatible endpoints">Custom Base URL</Label>
          <input
            type="text"
            placeholder="e.g. https://api.deepseek.com/v1"
            value={form.llm_api?.base_url ?? ''}
            onChange={(e) => setLlmApi('base_url', e.target.value)}
            className="w-full border border-slate-200 rounded-lg px-3 py-1.5 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-300"
          />
        </Field>
        <Field>
          <Label hint="Optional. Override provider default model">Custom Model</Label>
          <input
            type="text"
            placeholder="e.g. deepseek-chat / gpt-4o-mini"
            value={form.llm_api?.model ?? ''}
            onChange={(e) => setLlmApi('model', e.target.value)}
            className="w-full border border-slate-200 rounded-lg px-3 py-1.5 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-300"
          />
        </Field>
        {form.llm.generate_patterns && (
          <Field>
            <Label>Patterns to generate</Label>
            <NumberInput value={form.llm.num_patterns} min={1} max={20} onChange={(v) => setLlm('num_patterns', v)} />
          </Field>
        )}
        <div className="col-span-2 flex flex-wrap gap-4 pt-1">
          <Toggle label="Generate item names" value={form.llm.generate_names} onChange={(v) => setLlm('generate_names', v)} />
          <Toggle label="Generate patterns via LLM" value={form.llm.generate_patterns} onChange={(v) => setLlm('generate_patterns', v)} />
          <Toggle label="Skip LLM calls (mock)" value={form.use_mock_llm} onChange={(v) => set('use_mock_llm', v)} />
        </div>
      </Section>

      {/* Ground-truth patterns (FIM) */}
      {!isHuim && (
        <Section title="Ground-truth Patterns (optional)" collapsible>
          <FIMGroundTruth
            items={form.groundtruth}
            onChange={(items) => set('groundtruth', items)}
          />
        </Section>
      )}

      {/* HUIM config */}
      {isHuim && form.huim && (
        <Section title="HUIM Parameters" collapsible>
          <Field>
            <Label>Profit Distribution</Label>
            <Select
              value={form.huim.profit_distribution}
              onChange={(v) => setHuim('profit_distribution', v as 'power_law' | 'uniform')}
              options={[
                { value: 'power_law', label: 'Power Law' },
                { value: 'uniform', label: 'Uniform' },
              ]}
            />
          </Field>
          <Field>
            <Label>Quantity Distribution</Label>
            <Select
              value={form.huim.quantity_distribution}
              onChange={(v) => setHuim('quantity_distribution', v as 'uniform' | 'power_law')}
              options={[
                { value: 'uniform', label: 'Uniform' },
                { value: 'power_law', label: 'Power Law' },
              ]}
            />
          </Field>
          <Field>
            <Label>Profit Min</Label>
            <NumberInput
              value={form.huim.profit_range[0]}
              min={1}
              onChange={(v) =>
                setHuim('profit_range', [v, form.huim!.profit_range[1]])
              }
            />
          </Field>
          <Field>
            <Label>Profit Max</Label>
            <NumberInput
              value={form.huim.profit_range[1]}
              min={1}
              onChange={(v) =>
                setHuim('profit_range', [form.huim!.profit_range[0], v])
              }
            />
          </Field>
          <Field>
            <Label>Quantity Min</Label>
            <NumberInput
              value={form.huim.quantity_range[0]}
              min={1}
              onChange={(v) =>
                setHuim('quantity_range', [v, form.huim!.quantity_range[1]])
              }
            />
          </Field>
          <Field>
            <Label>Quantity Max</Label>
            <NumberInput
              value={form.huim.quantity_range[1]}
              min={1}
              onChange={(v) =>
                setHuim('quantity_range', [form.huim!.quantity_range[0], v])
              }
            />
          </Field>
          <Field>
            <Label hint="Minimum total utility threshold">Min Utility</Label>
            <NumberInput
              value={form.huim.min_utility_threshold}
              min={1}
              onChange={setHuimMinUtility}
            />
          </Field>
          <RecommendationCard
            title="Recommended min utility interval"
            lower={huimRecommendation.lower}
            upper={huimRecommendation.upper}
            value={form.huim.min_utility_threshold}
            onApplyRecommended={() =>
              setHuimMinUtility(Math.round((huimRecommendation.lower + huimRecommendation.upper) / 2))
            }
          />
          <Field>
            <Label hint="Fraction of items with decoupled profit/utility">Decouple Ratio</Label>
            <NumberInput
              value={form.huim.decouple_ratio}
              min={0}
              max={1}
              step={0.05}
              onChange={(v) => setHuim('decouple_ratio', v)}
            />
          </Field>
        </Section>
      )}

      {isHuim && form.huim && (
        <Section title="Ground-truth HUIs (optional)" collapsible>
          <HUIMGroundTruth
            patterns={form.groundtruth}
            huis={form.huim.ground_truth_huis}
            minUtility={form.huim.min_utility_threshold}
            onChange={(patterns, huis) =>
              setForm((f) => ({
                ...f,
                groundtruth: patterns,
                huim: f.huim ? { ...f.huim, ground_truth_huis: huis } : null,
              }))
            }
          />
        </Section>
      )}

      {/* Parameter warnings */}
      {warnings.length > 0 && (
        <div className="space-y-2">
          {warnings.map((msg, i) => (
            <div
              key={i}
              className="flex gap-2 text-sm text-amber-700 bg-amber-50 border border-amber-200 rounded-lg p-3"
            >
              <AlertTriangle size={15} className="flex-shrink-0 mt-0.5 text-amber-500" />
              <span>{msg}</span>
            </div>
          ))}
        </div>
      )}

      {/* Error */}
      {error && (
        <div className="text-sm text-red-600 bg-red-50 border border-red-200 rounded-lg p-3">
          {error}
        </div>
      )}

      {/* Submit */}
      <button
        type="submit"
        disabled={submitting}
        className="w-full flex items-center justify-center gap-2 px-4 py-3 bg-indigo-600 text-white rounded-xl font-semibold text-sm hover:bg-indigo-700 disabled:opacity-60 disabled:cursor-not-allowed transition-colors"
      >
        {submitting ? (
          <>Submitting…</>
        ) : (
          <>
            <Play size={15} />
            Generate Dataset
          </>
        )}
      </button>
    </form>
  );
}
