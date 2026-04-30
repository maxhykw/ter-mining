// ── Sub-configs ────────────────────────────────────────────────────────────

export interface LLMConfig {
  provider: 'openai' | 'deepseek' | 'gemini';
  domain: string;
  generate_names: boolean;
  generate_patterns: boolean;
  num_patterns: number;
  print_patterns_with_names: boolean;
}

export interface LLMApiOverride {
  api_key?: string | null;
  base_url?: string | null;
  model?: string | null;
}

export interface StatisticalConfig {
  powerlaw_alpha: number;
  length_distribution: 'negative_binomial' | 'geometric' | 'uniform' | 'power_law';
  random_seed: number | null;
}

export interface GroundTruthPattern {
  itemset: number[];
  target_support: number;
}

export interface GroundTruthHUI {
  itemset: number[];
  target_utility: number;
}

export interface HUIMConfig {
  profit_distribution: 'power_law' | 'uniform';
  profit_range: [number, number];
  quantity_distribution: 'uniform' | 'power_law';
  quantity_range: [number, number];
  min_utility_threshold: number;
  decouple_ratio: number;
  ground_truth_huis: GroundTruthHUI[];
}

// ── Main request ────────────────────────────────────────────────────────────

export interface GenerateRequest {
  dataset_name?: string;
  mode: 'fim' | 'huim';
  llm: LLMConfig;
  llm_api?: LLMApiOverride | null;
  num_transactions: number;
  num_items: number;
  avg_length: number;
  density: number;
  groundtruth: GroundTruthPattern[];
  pattern_overlap: number;
  noise_ratio: number;
  statistical: StatisticalConfig;
  huim: HUIMConfig | null;
  use_mock_llm: boolean;
}

// ── Responses ───────────────────────────────────────────────────────────────

export interface GenerateResponse {
  job_id: string;
}

export interface JobResult {
  statistics: Record<string, number | string>;
  files: Record<string, string>;
}

export type JobStatus = 'pending' | 'running' | 'done' | 'error';

export interface JobStatusResponse {
  job_id: string;
  mode: 'fim' | 'huim';
  name?: string | null;
  status: JobStatus;
  progress: number;
  logs: string[];
  result: JobResult | null;
  error: string | null;
}

export interface JobSummary {
  job_id: string;
  mode: 'fim' | 'huim';
  name?: string | null;
  status: JobStatus;
  progress: number;
}

// ── Defaults ────────────────────────────────────────────────────────────────

export const DEFAULT_FIM_REQUEST: GenerateRequest = {
  mode: 'fim',
  llm: {
    provider: 'deepseek',
    domain: 'grocery_store',
    generate_names: true,
    generate_patterns: true,
    num_patterns: 5,
    print_patterns_with_names: true,
  },
  llm_api: null,
  num_transactions: 1000,
  num_items: 200,
  avg_length: 8,
  density: 0.04,
  groundtruth: [],
  pattern_overlap: 0.0,
  noise_ratio: 0.15,
  statistical: {
    powerlaw_alpha: 2.0,
    length_distribution: 'negative_binomial',
    random_seed: 42,
  },
  huim: null,
  use_mock_llm: false,
};

export const DEFAULT_HUIM_REQUEST: GenerateRequest = {
  ...DEFAULT_FIM_REQUEST,
  mode: 'huim',
  huim: {
    profit_distribution: 'power_law',
    profit_range: [1, 100],
    quantity_distribution: 'uniform',
    quantity_range: [1, 5],
    min_utility_threshold: 15000,
    decouple_ratio: 0.3,
    ground_truth_huis: [],
  },
};
