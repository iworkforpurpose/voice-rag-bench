import { readFile } from 'node:fs/promises';
import path from 'node:path';

export interface LatencyBreakdown {
  eot_ms: number;
  asr_ms: number;
  rag_ms: number;
  llm_ttft_ms: number;
  tts_ttfb_ms: number;
  avatar_sync_ms: number;
  e2e_ms: number;
}

export interface CostBreakdown {
  stt: number;
  llm: number;
  tts: number;
  runtime: number;
  avatar: number;
  total: number;
}

export interface BenchmarkQuerySample {
  id: string;
  language: string;
  category: string;
  query: string;
  rag_ms: number;
  low_confidence: boolean;
  include_archived: boolean;
  top_doc_id: string;
}

export interface BenchmarkConfiguration {
  id: string;
  label: string;
  orchestration: string;
  orchestration_label: string;
  asr: string;
  asr_label: string;
  tts: string;
  tts_model: string;
  tts_label: string;
  mode: 'voice_only' | 'avatar' | string;
  mode_label: string;
  provider_stack: Record<string, string>;
  latency_p50_ms: LatencyBreakdown;
  latency_p95_ms: LatencyBreakdown;
  cost_per_minute_usd: number;
  cost_breakdown_per_minute_usd: CostBreakdown;
  samples_count: number;
  data_source: string;
}

export interface BenchmarkComparisonRow {
  key: string;
  label: string;
  avg_p50_e2e_ms: number;
  avg_p95_e2e_ms: number;
  min_cost_per_minute_usd: number;
  max_cost_per_minute_usd: number;
}

export interface BenchmarksData {
  schema_version: string;
  generated_at: string;
  mode: string;
  rag_embedder: string;
  knowledge_pack: string;
  assumptions: {
    turns_per_minute: number;
    avg_input_tokens_per_turn: number;
    avg_output_tokens_per_turn: number;
    avg_tts_chars_per_turn: number;
    pricing_source: string;
    cloud_hops_source: string;
    rag_hops_source: string;
  };
  queries: BenchmarkQuerySample[];
  configurations: BenchmarkConfiguration[];
  comparisons: {
    by_orchestration: BenchmarkComparisonRow[];
    by_asr: BenchmarkComparisonRow[];
    by_tts: BenchmarkComparisonRow[];
    by_mode: BenchmarkComparisonRow[];
  };
}

export interface EvalLatencyStats {
  p50: number;
  p95: number;
  mean: number;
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
