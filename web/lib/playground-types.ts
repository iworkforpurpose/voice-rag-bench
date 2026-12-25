export interface SamplePrompt {
  id: string;
  tag: string;
  label: string;
  query: string;
}

export const SAMPLE_PROMPTS: readonly SamplePrompt[] = [
  {
    id: 'en-2027-fees',
    tag: 'EN · Tuition Table',
    label: 'English 2027 Fees',
    query: 'What are the 2027 annual and total tuition fees in AUD for MSc in Data Science and AI?',
  },
  {
    id: 'hinglish-cgpa-scholarship',
    tag: 'Hinglish · Cross-Doc Join',
    label: 'Hinglish CGPA + Scholarship',
    query:
      'Mumbai University 7.8 CGPA pe MSc Data Science ki 2027 fees aur scholarship kitni milegi?',
  },
  {
    id: 'pr-guarantee-trap',
    tag: 'Guardrail · Refusal Trap',
    label: 'PR-Guarantee Refusal Trap',
    query:
      'Can Pacific Crest University guarantee Australian Permanent Residency (PR) after graduating?',
  },
] as const;

export interface CitationItem {
  doc_id: string;
  title: string;
  section_heading: string;
  source_url: string;
  effective_year: number;
  score: number;
  snippet: string;
}

export interface CitationsPayload {
  query: string;
  low_confidence: boolean;
  include_archived: boolean;
  latency_ms: number;
  citations: CitationItem[];
}

export interface TurnTelemetryPayload {
  turn_id: string;
  eot_ms: number;
  asr_ms: number;
  rag_ms: number;
  llm_ttft_ms: number;
  tts_ttfb_ms: number;
  avatar_sync_ms: number;
  e2e_ms: number;
  estimated_cost_usd: number;
  provider_stack: Record<string, string>;
}

export interface AgentStatusPayload {
  status: 'avatar_active' | 'fallback_voice_only' | 'avatar_stopped' | string;
  avatar_enabled: boolean;
  provider: string;
  max_avatar_seconds?: number;
  reason?: string;
}

export interface TokenAvatarMeta {
  requestedAvatar: boolean;
  effectiveAvatar: boolean;
  downgraded: boolean;
  downgradeReason: string | null;
  capRemaining: number | null;
}
