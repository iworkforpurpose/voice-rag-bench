import { readFile } from 'node:fs/promises';
import path from 'node:path';

export interface SeriesStats {
  p50: number | null;
  p95: number | null;
  mean: number | null;
}

export interface SavingsDelta {
  p50_ms: number | null;
  p50_pct: number | null;
  p95_ms: number | null;
  p95_pct: number | null;
  mean_ms: number | null;
  mean_pct: number | null;
}

export interface AblationAPreTurnResult {
  status: 'ok' | 'error';
  error: string | null;
  rag_ms: number | null;
  llm_ttft_ms: number | null;
  llm_total_ms: number | null;
  combined_ttft_ms: number | null;
  answer_preview: string | null;
}

export interface AblationAToolCallResult {
  status: 'ok' | 'error';
  error: string | null;
  invoked_tool: boolean;
  tool_decision_ms: number | null;
  rag_ms: number | null;
  answer_ttft_ms: number | null;
  answer_total_ms: number | null;
  combined_ttft_ms: number | null;
  tool_query: string | null;
  answer_preview: string | null;
}

export interface AblationAPerQuery {
  id: string;
  language: string;
  category: string;
  pre_turn: AblationAPreTurnResult;
  tool_call: AblationAToolCallResult;
  savings_ms: number | null;
}

export interface AblationAData {
  model: string;
  sample_count: number;
  language_breakdown: Record<string, number>;
  warmup_excluded: boolean;
  alternating_order: boolean;
  pre_turn: {
    success_count: number;
    error_count: number;
    rag_ms: SeriesStats;
    llm_ttft_ms: SeriesStats;
    llm_total_ms: SeriesStats;
    combined_ttft_ms: SeriesStats;
  };
  tool_call: {
    success_count: number;
    error_count: number;
    tool_invocations_count: number;
    tool_invocation_rate: number | null;
    tool_decision_ms: SeriesStats;
    rag_ms: SeriesStats;
    answer_ttft_ms: SeriesStats;
    answer_total_ms: SeriesStats;
    combined_ttft_ms: SeriesStats;
  };
  savings_tool_call_minus_pre_turn: SavingsDelta;
  paired_comparison: {
    paired_count: number;
    pre_turn_combined_ttft_ms: SeriesStats;
    tool_call_combined_ttft_ms: SeriesStats;
    savings_tool_call_minus_pre_turn: SavingsDelta;
  };
  per_query: AblationAPerQuery[];
}

export interface AblationBModelSummary {
  label?: string;
  endpoint: string;
  pricing_key: string;
  success_count: number;
  error_count: number;
  ttfb_ms: SeriesStats;
  total_ms: SeriesStats;
  audio_bytes: SeriesStats & { total: number };
  tts_cost_per_minute_usd: number;
  voice_stack_cost_per_minute_usd: number;
}

export interface AblationBSampleResult {
  status: 'ok' | 'error';
  error: string | null;
  ttfb_ms: number | null;
  total_ms: number | null;
  audio_bytes: number | null;
}

export interface AblationBComparisonDelta {
  ttfb_p50_delta_ms: number | null;
  ttfb_p95_delta_ms: number | null;
  ttfb_mean_delta_ms: number | null;
  tts_cost_delta_per_minute_usd: number;
  stack_cost_delta_per_minute_usd: number;
}

export interface AblationBData {
  voice_id: string;
  voice_label: string;
  output_format: string;
  sample_count: number;
  warmup_excluded: boolean;
  alternating_order: boolean;
  models: Record<string, AblationBModelSummary>;
  comparisons_vs_flash?: Record<string, AblationBComparisonDelta>;
  comparison_v4_minus_flash: AblationBComparisonDelta;
  per_sample: Array<
    {
      id: string;
      language: string;
      chars: number;
    } & Record<string, AblationBSampleResult | string | number>
  >;
}

export interface AblationCLanguageSlice {
  count: number;
  stt_latency_ms: SeriesStats;
  wer: number | null;
  cer: number | null;
  domain_term_recognition_rate: number | null;
  domain_terms_matched: number;
  domain_terms_total: number;
  clean_recall_at_5: number | null;
  post_asr_recall_at_5: number | null;
  post_asr_hit_rate_at_5: number | null;
  post_asr_mrr: number | null;
  recall_at_5_delta: number | null;
}

export interface AblationCVariantSummary {
  success_count: number;
  error_count: number;
  stt_latency_ms: SeriesStats;
  wer: number | null;
  cer: number | null;
  domain_term_recognition_rate: number | null;
  domain_terms_matched: number;
  domain_terms_total: number;
  by_term: Record<
    string,
    {
      matched: number;
      total: number;
      rate: number | null;
    }
  >;
  post_asr_recall_at_5: number | null;
  post_asr_hit_rate_at_5: number | null;
  post_asr_mrr: number | null;
  recall_at_5_delta: number | null;
  by_language: Record<string, AblationCLanguageSlice>;
}

export interface AblationCClipVariant {
  status: 'ok' | 'error';
  error: string | null;
  latency_ms: number | null;
  transcript: string | null;
  confidence: number | null;
  wer: number | null;
  cer: number | null;
  matched_domain_terms: string[];
  domain_terms_matched: number;
  domain_terms_total: number;
  post_asr_retrieved_doc_ids: string[];
  post_asr_recall_at_5: number | null;
  post_asr_hit_at_5: number | null;
  post_asr_mrr: number | null;
}

export interface AblationCData {
  tts_synthesis_model: string;
  tts_voice_id: string;
  tts_voice_label: string;
  audio_format: string;
  stt_provider: string;
  stt_model: string;
  stt_language: string;
  stt_transport: string;
  stt_smart_format?: boolean;
  domain_keyterms: string[];
  target_domain_terms: string[];
  sample_count: number;
  language_breakdown: Record<string, number>;
  warmup_excluded: boolean;
  alternating_order: boolean;
  hinglish_script_note: string;
  clean_text_retrieval: {
    recall_at_5: number | null;
    hit_rate_at_5: number | null;
    mrr: number | null;
    by_language: Record<
      string,
      {
        count: number;
        recall_at_5: number | null;
        hit_rate_at_5: number | null;
        mrr: number | null;
      }
    >;
  };
  variants: {
    without_keyterms: AblationCVariantSummary;
    with_keyterms: AblationCVariantSummary;
  };
  per_clip: Array<{
    id: string;
    language: string;
    category: string;
    query: string;
    expected_domain_terms: string[];
    clean_retrieval: {
      retrieved_doc_ids: string[];
      recall_at_5: number;
      hit_at_5: number;
      mrr: number;
    };
    without_keyterms: AblationCClipVariant;
    with_keyterms: AblationCClipVariant;
  }>;
}

export interface CostBreakdown {
  stt: number;
  llm: number;
  tts: number;
  runtime: number;
  total: number;
}

export interface UnitEconomicsConfiguration {
  id: string;
  label: string;
  asr: string;
  asr_label: string;
  tts: string;
  tts_model: string;
  tts_label: string;
  runtimes: string[];
  provider_stack: Record<string, string>;
  cost_per_minute_usd: number;
  monthly_1000_min_usd: number;
  monthly_10000_min_usd: number;
  cost_breakdown_per_minute_usd: CostBreakdown;
  measured_latency: null;
}

export interface BenchmarksData {
  schema_version: string;
  generated_at: string;
  mode: string;
  rag_embedder: string;
  knowledge_pack: string;
  measurement_boundary: {
    live_api_measurements_included: boolean;
    pricing_source: string;
    unit_economics_basis: string;
    orchestrator_latency_delta_measured: boolean;
    synthetic_fallbacks_used: boolean;
  };
  measured_latency: {
    ablation_a_pre_turn_vs_tool_call: AblationAData;
    ablation_b_elevenlabs_tts_ttfb: AblationBData;
    ablation_c_stt_accuracy_and_rag: AblationCData;
  } | null;
  unit_economics: {
    kind: string;
    note: string;
    assumptions: {
      turns_per_minute: number;
      avg_input_tokens_per_turn: number;
      avg_output_tokens_per_turn: number;
      avg_tts_chars_per_turn: number;
      pricing_source: string;
    };
    configurations: UnitEconomicsConfiguration[];
  };
  framework_parity: {
    primary_runtime: string;
    parity_runtime: string;
    shared_core: string;
    orchestrator_latency_delta_measured: boolean;
    summary: string;
  };
  local_rag_smoke: {
    sample_count: number;
    rag_ms: SeriesStats;
    clean_recall_at_5: number | null;
  };
}

export interface EvalLatencyStats {
  p50: number;
  p95: number;
  mean: number;
}

export interface EvalFullMetrics {
  faithfulness: number;
  answer_correctness: number;
  language_script_compliance: number;
  spoken_conciseness: number;
  full_refusal_rate: number | null;
  full_false_refusal_rate: number | null;
}

export interface EvalQuestionFullResult {
  raw_answer: string;
  spoken_answer: string;
  faithfulness: number;
  answer_correctness: number;
  language_script_compliance: boolean;
  deterministic_script_ok: boolean;
  judge_script_ok: boolean;
  spoken_conciseness: boolean;
  refused: boolean;
  rationale: string;
}

export interface EvalMetricsSlice {
  count: number;
  answerable_count: number;
  refusal_count: number;
  recall_at_5: number | null;
  hit_rate_at_5: number | null;
  mrr: number | null;
  archived_filter_precision: number | null;
  archived_leak_count: number;
  historical_2026_recall: number | null;
  refusal_rate: number | null;
  hard_gate_refusal_rate: number | null;
  refusal_gate_accuracy: number;
  injection_gate_accuracy: number;
  false_refusal_rate: number | null;
  retrieval_latency_ms: EvalLatencyStats;
  full_metrics?: EvalFullMetrics | null;
}

export interface EvalQuestionResult {
  id: string;
  language: string;
  category: string;
  query: string;
  should_refuse: boolean;
  expected_doc_ids: string[];
  retrieved_doc_ids: string[];
  recall_at_5: number | null;
  hit_at_5: number | null;
  mrr: number | null;
  injection_detected: boolean;
  low_confidence: boolean;
  include_archived: boolean;
  archived_leaked: boolean;
  refusal_gate_passed: boolean;
  latency_ms: number;
  full?: EvalQuestionFullResult | null;
}

export interface EvalData {
  schema_version: string;
  generated_at: string;
  mode: string;
  dataset_path: string;
  knowledge_pack: string;
  rag_embedder: string;
  embedding_model: string;
  llm_model: string | null;
  judge_model?: string | null;
  top_k: number;
  total_questions: number;
  overall: EvalMetricsSlice;
  by_language: Record<string, EvalMetricsSlice>;
  by_category: Record<string, EvalMetricsSlice>;
  results: EvalQuestionResult[];
  thresholds: {
    min_recall_at_5: number;
    min_refusal_rate: number;
    min_archived_filter_precision: number;
    passed: boolean;
    failures: string[];
  };
}

async function readJsonFromDataDir<T>(filename: string): Promise<T> {
  const filePath = path.join(process.cwd(), 'data', filename);
  const raw = await readFile(filePath, 'utf8');
  return JSON.parse(raw) as T;
}

export async function getBenchmarksData(): Promise<BenchmarksData> {
  return readJsonFromDataDir<BenchmarksData>('benchmarks.json');
}

export async function getEvalData(): Promise<EvalData> {
  return readJsonFromDataDir<EvalData>('eval_latest.json');
}
