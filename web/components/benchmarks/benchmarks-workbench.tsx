'use client';

import { useMemo, useState } from 'react';
import { AlertTriangle, SlidersHorizontal } from 'lucide-react';
import { EmptyState, type KpiCell, KpiStrip } from '@/components/ui/async-states';
import { Button } from '@/components/ui/button';
import { DisclosureDrawer } from '@/components/ui/disclosure-drawer';
import { SegmentedTabs } from '@/components/ui/segmented-tabs';
import type { BenchmarksData } from '@/lib/dashboard-data';
import { cn } from '@/lib/shadcn/utils';

type BenchTab = 'ablations' | 'economics';
type DrawerScope = 'ablation-a' | 'ablation-c' | null;

function formatMs(ms: number | null | undefined, digits = 1): string {
  if (ms === null || ms === undefined || Number.isNaN(ms)) return '--';
  return `${ms.toFixed(digits)} ms`;
}

function formatPct(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '--';
  return `${(value * 100).toFixed(digits)}%`;
}

function formatCostPerMin(usd: number): string {
  return `$${usd.toFixed(4)}`;
}

function formatMonthly(usdPerMin: number, minutes: number): string {
  return `$${(usdPerMin * minutes).toLocaleString('en-US', {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  })}`;
}

export function BenchmarksWorkbench({ data }: { data: BenchmarksData }) {
  const [activeTab, setActiveTab] = useState<BenchTab>('ablations');
  const [drawerScope, setDrawerScope] = useState<DrawerScope>(null);
  const [monthlyMinutes, setMonthlyMinutes] = useState<number>(10000);

  const abA = data.measured_latency?.ablation_a_pre_turn_vs_tool_call ?? null;
  const abB = data.measured_latency?.ablation_b_elevenlabs_tts_ttfb ?? null;
  const abC = data.measured_latency?.ablation_c_stt_accuracy_and_rag ?? null;

  const flashModel = abB?.models.eleven_flash_v2_5 ?? null;
  const turboV25Model = abB?.models.eleven_turbo_v2_5 ?? null;
  const v4TurboModel = abB?.models.eleven_v4_turbo ?? null;
  const v4Model = abB?.models.eleven_v4 ?? null;

  const ttsRows = useMemo(
    () =>
      abB
        ? (
            [
              ['eleven_flash_v2_5', flashModel],
              ['eleven_turbo_v2_5', turboV25Model],
              ['eleven_v4_turbo', v4TurboModel],
              ['eleven_v4', v4Model],
            ] as const
          ).flatMap(([modelId, stats]) => (stats ? ([[modelId, stats]] as const) : []))
        : [],
    [abB, flashModel, turboV25Model, v4TurboModel, v4Model]
  );

  const sortedUnitConfigs = useMemo(
    () =>
      [...data.unit_economics.configurations].sort(
        (a, b) => a.cost_per_minute_usd - b.cost_per_minute_usd
      ),
    [data.unit_economics.configurations]
  );
  const costFloor = sortedUnitConfigs[0];

  const kpiItems: KpiCell[] = [
    {
      id: 'pre-turn-savings',
      label: 'Pre-Turn Savings (Paired)',
      value: abA ? formatMs(abA.paired_comparison.savings_tool_call_minus_pre_turn.p50_ms) : '--',
      detail: abA
        ? `${abA.paired_comparison.savings_tool_call_minus_pre_turn.p50_pct?.toFixed(1) ?? '--'}% p50 cut (${abA.paired_comparison.paired_count} pairs)`
        : 'Offline pricing-only mode',
      accent: true,
    },
    {
      id: 'tts-ttfb',
      label: 'Flash / v4 Turbo / v4 p50',
      value: flashModel ? formatMs(flashModel.ttfb_ms.p50) : '--',
      detail:
        v4TurboModel && v4Model
          ? `v4_turbo ${formatMs(v4TurboModel.ttfb_ms.p50)} · v4 ${formatMs(v4Model.ttfb_ms.p50)}`
          : 'Measured ElevenLabs streaming TTFB',
    },
    {
      id: 'post-asr-recall',
      label: 'Post-ASR Recall@5',
      value: abC ? formatPct(abC.variants.with_keyterms.post_asr_recall_at_5) : '--',
      detail: abC
        ? `Clean ${formatPct(abC.clean_text_retrieval.recall_at_5)} · MRR ${abC.variants.with_keyterms.post_asr_mrr?.toFixed(3) ?? '--'}`
        : 'Clean vs. Deepgram Nova-3 Multi',
    },
    {
      id: 'cost-floor',
      label: 'Published Cost Floor',
      value: costFloor ? `${formatCostPerMin(costFloor.cost_per_minute_usd)}/min` : '--',
      detail: costFloor
        ? `${formatMonthly(costFloor.cost_per_minute_usd, 10000)} per 10k min (pricing math)`
        : 'DEFAULT_PRICING',
    },
  ];

  const tabOptions = [
    { id: 'ablations' as const, label: 'Measured Ablations (A-C)' },
    {
      id: 'economics' as const,
      label: 'Unit Economics & Parity',
      count: sortedUnitConfigs.length,
    },
  ];

  return (
    <main className="mx-auto flex w-full max-w-7xl flex-col gap-6 px-4 py-6 sm:px-6 sm:py-8">
      {/* Header */}
      <header className="grid grid-cols-1 rounded-sm border border-[var(--hairline)] bg-[var(--surface)] lg:grid-cols-12">
        <div className="px-4 py-5 sm:px-6 lg:col-span-8">
          <p className="font-mono text-xs text-[var(--ink-muted)]">
            Measured Voice RAG Ablations &amp; Unit Economics
          </p>
          <h1 className="mt-2 text-2xl font-semibold tracking-tight text-[var(--ink)]">
            Live Voice Pipeline Benchmarks
          </h1>
          <p className="mt-2 max-w-3xl text-sm leading-relaxed text-[var(--ink-secondary)]">
            Three live-API ablations across{' '}
            <code className="font-mono text-xs text-[var(--ink)]">{data.knowledge_pack}</code> (
            <code className="font-mono text-xs text-[var(--ink)]">{data.rag_embedder}</code>)
            separated cleanly from published vendor pricing math.
          </p>
        </div>

        <dl className="grid grid-cols-2 gap-x-4 gap-y-2 border-t border-[var(--hairline)] bg-[var(--surface-inset)] px-4 py-5 font-mono text-xs sm:grid-cols-4 lg:col-span-4 lg:grid-cols-2 lg:border-t-0 lg:border-l">
          <div>
            <dt className="text-[var(--ink-muted)]">Mode</dt>
            <dd className="mt-0.5 font-semibold text-[var(--ink)] uppercase">{data.mode}</dd>
          </div>
          <div>
            <dt className="text-[var(--ink-muted)]">Schema</dt>
            <dd className="mt-0.5 font-semibold text-[var(--ink)]">v{data.schema_version}</dd>
          </div>
          <div>
            <dt className="text-[var(--ink-muted)]">Generated</dt>
            <dd className="mt-0.5 font-semibold text-[var(--ink)] tabular-nums">
              {data.generated_at.slice(0, 10)}
            </dd>
          </div>
          <div>
            <dt className="text-[var(--ink-muted)]">Smoke Recall@5</dt>
            <dd className="mt-0.5 font-semibold text-[var(--ink)] tabular-nums">
              {formatPct(data.local_rag_smoke.clean_recall_at_5, 0)}
            </dd>
          </div>
        </dl>
      </header>

      {/* Strict 4-KPI Strip */}
      <KpiStrip label="Measured benchmark key indicators" items={kpiItems} />

      {/* Section Tabs */}
      <section className="rounded-sm border border-[var(--hairline)] bg-[var(--surface)]">
        <SegmentedTabs
          idPrefix="bench"
          label="Benchmark sections"
          options={tabOptions}
          value={activeTab}
          onChange={setActiveTab}
        />

        {activeTab === 'ablations' && (
          <div
            role="tabpanel"
            aria-labelledby="bench-tab-ablations"
            className="divide-y divide-[var(--hairline)]"
          >
            {!data.measured_latency ? (
              <div className="p-6">
                <EmptyState
                  title="Offline pricing-only mode active"
                  description={`benchmarks.json was generated in ${data.mode} mode with measured_latency: null. Run eval/run_audio_bench.py --mode measured to populate live API measurements.`}
                  actionLabel="Inspect Unit Economics"
                  onAction={() => setActiveTab('economics')}
                />
              </div>
            ) : (
              <>
                {/* Ablation A */}
                {abA && (
                  <div className="py-5">
                    <div className="flex flex-wrap items-start justify-between gap-3 px-4 pb-4 sm:px-6">
                      <div>
                        <h2
                          id="ablation-a-heading"
                          className="font-mono text-sm font-semibold text-[var(--ink)]"
                        >
                          Ablation A: Pre-Turn RAG vs. Tool-Call RAG ({abA.model})
                        </h2>
                        <p className="mt-1 text-xs text-[var(--ink-secondary)]">
                          Single-hop context injection (pre_turn) vs. two-hop function round-trip
                          (tool_call) across {abA.sample_count} bilingual queries.
                        </p>
                      </div>

                      <Button
                        type="button"
                        variant="outline"
                        size="sm"
                        onClick={() => setDrawerScope('ablation-a')}
                      >
                        <SlidersHorizontal className="size-4" aria-hidden="true" />
                        <span>Inspect {abA.per_query.length} queries</span>
                      </Button>
                    </div>

                    {(abA.pre_turn.error_count > 0 || abA.tool_call.error_count > 0) && (
                      <div className="mx-4 mb-4 flex items-start gap-2 rounded-sm border border-[var(--status-warn)] bg-[var(--status-warn-bg)] px-3 py-2 font-mono text-xs text-[var(--status-warn)] sm:mx-6">
                        <AlertTriangle className="mt-0.5 size-4 shrink-0" aria-hidden="true" />
                        <span>
                          Free-tier 500 RPD quota hit mid-run: pre_turn {abA.pre_turn.success_count}
                          /{abA.sample_count}, tool_call {abA.tool_call.success_count}/
                          {abA.sample_count} ({abA.paired_comparison.paired_count} matched EN
                          pairs).
                        </span>
                      </div>
                    )}

                    <div
                      tabIndex={0}
                      role="region"
                      aria-labelledby="ablation-a-heading"
                      className="table-region border-t border-[var(--hairline)]"
                    >
                      <table className="data-table data-table-stackable text-left text-xs">
                        <caption className="sr-only">
                          Pre-Turn RAG versus Tool-Call RAG latency metrics in milliseconds
                        </caption>
                        <thead>
                          <tr className="border-b border-[var(--hairline)] font-mono text-xs text-[var(--ink-muted)] uppercase">
                            <th scope="col" className="px-4 py-2.5 font-semibold sm:px-6">
                              Configuration
                            </th>
                            <th scope="col" className="px-3 py-2.5 text-right font-semibold">
                              Success / N
                            </th>
                            <th scope="col" className="px-3 py-2.5 text-right font-semibold">
                              Decision
                            </th>
                            <th scope="col" className="px-3 py-2.5 text-right font-semibold">
                              RAG p50
                            </th>
                            <th scope="col" className="px-3 py-2.5 text-right font-semibold">
                              Answer TTFT p50
                            </th>
                            <th scope="col" className="px-3 py-2.5 text-right font-semibold">
                              Combined p50
                            </th>
                            <th scope="col" className="px-3 py-2.5 text-right font-semibold">
                              Combined p95
                            </th>
                            <th
                              scope="col"
                              className="px-4 py-2.5 text-right font-semibold sm:px-6"
                            >
                              Combined Mean
                            </th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-[var(--hairline)]">
                          <tr
                            data-highlight="true"
                            className="bg-[var(--accent-subtle)] hover:bg-[var(--surface-inset)]"
                          >
                            <th
                              scope="row"
                              className="px-4 py-2.5 font-semibold text-[var(--ink)] sm:px-6"
                            >
                              pre_turn (Matched Pairs, n={abA.paired_comparison.paired_count})
                            </th>
                            <td
                              data-label="Success / N"
                              className="px-3 py-2.5 text-right font-mono"
                            >
                              {abA.paired_comparison.paired_count}/
                              {abA.paired_comparison.paired_count}
                            </td>
                            <td
                              data-label="Decision"
                              className="px-3 py-2.5 text-right font-mono text-[var(--ink-muted)]"
                            >
                              0.0 ms (skipped)
                            </td>
                            <td data-label="RAG p50" className="px-3 py-2.5 text-right font-mono">
                              {formatMs(abA.pre_turn.rag_ms.p50)}
                            </td>
                            <td
                              data-label="Answer TTFT p50"
                              className="px-3 py-2.5 text-right font-mono"
                            >
                              {formatMs(abA.pre_turn.llm_ttft_ms.p50)}
                            </td>
                            <td
                              data-label="Combined p50"
                              className="px-3 py-2.5 text-right font-mono font-semibold text-[var(--accent)]"
                            >
                              {formatMs(abA.paired_comparison.pre_turn_combined_ttft_ms.p50)}
                            </td>
                            <td
                              data-label="Combined p95"
                              className="px-3 py-2.5 text-right font-mono"
                            >
                              {formatMs(abA.paired_comparison.pre_turn_combined_ttft_ms.p95)}
                            </td>
                            <td
                              data-label="Combined Mean"
                              className="px-4 py-2.5 text-right font-mono sm:px-6"
                            >
                              {formatMs(abA.paired_comparison.pre_turn_combined_ttft_ms.mean)}
                            </td>
                          </tr>

                          <tr className="hover:bg-[var(--surface-inset)]">
                            <th
                              scope="row"
                              className="px-4 py-2.5 font-normal text-[var(--ink)] sm:px-6"
                            >
                              tool_call (Matched Pairs,{' '}
                              {formatPct(abA.tool_call.tool_invocation_rate, 0)} invoked)
                            </th>
                            <td
                              data-label="Success / N"
                              className="px-3 py-2.5 text-right font-mono"
                            >
                              {abA.tool_call.success_count}/{abA.sample_count}
                            </td>
                            <td data-label="Decision" className="px-3 py-2.5 text-right font-mono">
                              {formatMs(abA.tool_call.tool_decision_ms.p50)}
                            </td>
                            <td data-label="RAG p50" className="px-3 py-2.5 text-right font-mono">
                              {formatMs(abA.tool_call.rag_ms.p50)}
                            </td>
                            <td
                              data-label="Answer TTFT p50"
                              className="px-3 py-2.5 text-right font-mono"
                            >
                              {formatMs(abA.tool_call.answer_ttft_ms.p50)}
                            </td>
                            <td
                              data-label="Combined p50"
                              className="px-3 py-2.5 text-right font-mono"
                            >
                              {formatMs(abA.paired_comparison.tool_call_combined_ttft_ms.p50)}
                            </td>
                            <td
                              data-label="Combined p95"
                              className="px-3 py-2.5 text-right font-mono"
                            >
                              {formatMs(abA.paired_comparison.tool_call_combined_ttft_ms.p95)}
                            </td>
                            <td
                              data-label="Combined Mean"
                              className="px-4 py-2.5 text-right font-mono sm:px-6"
                            >
                              {formatMs(abA.paired_comparison.tool_call_combined_ttft_ms.mean)}
                            </td>
                          </tr>

                          <tr className="hover:bg-[var(--surface-inset)]">
                            <th
                              scope="row"
                              className="px-4 py-2.5 font-normal text-[var(--ink)] sm:px-6"
                            >
                              pre_turn (All Completed incl. Throttled Tail)
                            </th>
                            <td
                              data-label="Success / N"
                              className="px-3 py-2.5 text-right font-mono"
                            >
                              {abA.pre_turn.success_count}/{abA.sample_count}
                            </td>
                            <td
                              data-label="Decision"
                              className="px-3 py-2.5 text-right font-mono text-[var(--ink-muted)]"
                            >
                              0.0 ms
                            </td>
                            <td data-label="RAG p50" className="px-3 py-2.5 text-right font-mono">
                              {formatMs(abA.pre_turn.rag_ms.p50)}
                            </td>
                            <td
                              data-label="Answer TTFT p50"
                              className="px-3 py-2.5 text-right font-mono"
                            >
                              {formatMs(abA.pre_turn.llm_ttft_ms.p50)}
                            </td>
                            <td
                              data-label="Combined p50"
                              className="px-3 py-2.5 text-right font-mono"
                            >
                              {formatMs(abA.pre_turn.combined_ttft_ms.p50)}
                            </td>
                            <td
                              data-label="Combined p95"
                              className="px-3 py-2.5 text-right font-mono text-[var(--status-warn)]"
                            >
                              {formatMs(abA.pre_turn.combined_ttft_ms.p95)}
                            </td>
                            <td
                              data-label="Combined Mean"
                              className="px-4 py-2.5 text-right font-mono sm:px-6"
                            >
                              {formatMs(abA.pre_turn.combined_ttft_ms.mean)}
                            </td>
                          </tr>
                        </tbody>
                      </table>
                    </div>

                    <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[var(--hairline)] bg-[var(--surface-inset)] px-4 py-2.5 font-mono text-xs sm:px-6">
                      <span className="text-[var(--ink-secondary)]">
                        Matched-pair savings (n={abA.paired_comparison.paired_count}):{' '}
                        <strong className="text-[var(--accent)]">
                          {formatMs(abA.paired_comparison.savings_tool_call_minus_pre_turn.p50_ms)}{' '}
                          (
                          {abA.paired_comparison.savings_tool_call_minus_pre_turn.p50_pct?.toFixed(
                            2
                          )}
                          % p50)
                        </strong>
                      </span>
                      <span className="text-[var(--ink-muted)]">
                        Tool invocations: {abA.tool_call.tool_invocations_count}/
                        {abA.tool_call.success_count}
                      </span>
                    </div>
                  </div>
                )}

                {/* Ablation B */}
                {abB && ttsRows.length > 0 && (
                  <div className="py-5">
                    <div className="px-4 pb-4 sm:px-6">
                      <h2
                        id="ablation-b-heading"
                        className="font-mono text-sm font-semibold text-[var(--ink)]"
                      >
                        Ablation B: ElevenLabs Streaming TTS TTFB ({ttsRows.length} Models ·
                        Alexandra · n={abB.sample_count})
                      </h2>
                      <p className="mt-1 text-xs text-[var(--ink-secondary)]">
                        Rotated alternating live streaming requests with warmup excluded (format{' '}
                        <code className="font-mono text-[var(--ink)]">{abB.output_format}</code>,
                        voice <code className="font-mono text-[var(--ink)]">{abB.voice_id}</code>).
                      </p>
                    </div>

                    <div
                      tabIndex={0}
                      role="region"
                      aria-labelledby="ablation-b-heading"
                      className="table-region border-t border-[var(--hairline)]"
                    >
                      <table className="data-table data-table-stackable text-left text-xs">
                        <caption className="sr-only">
                          ElevenLabs Flash v2.5, Turbo v2.5, v4 Turbo, and v4 streaming TTS latency
                        </caption>
                        <thead>
                          <tr className="border-b border-[var(--hairline)] font-mono text-xs text-[var(--ink-muted)] uppercase">
                            <th scope="col" className="px-4 py-2.5 font-semibold sm:px-6">
                              Model (Endpoint)
                            </th>
                            <th scope="col" className="px-3 py-2.5 text-right font-semibold">
                              TTFB p50
                            </th>
                            <th scope="col" className="px-3 py-2.5 text-right font-semibold">
                              TTFB p95
                            </th>
                            <th scope="col" className="px-3 py-2.5 text-right font-semibold">
                              Delta vs. Flash
                            </th>
                            <th scope="col" className="px-3 py-2.5 text-right font-semibold">
                              Total Synth p50
                            </th>
                            <th scope="col" className="px-3 py-2.5 text-right font-semibold">
                              Total Synth p95
                            </th>
                            <th scope="col" className="px-3 py-2.5 text-right font-semibold">
                              Audio Bytes
                            </th>
                            <th
                              scope="col"
                              className="px-4 py-2.5 text-right font-semibold sm:px-6"
                            >
                              TTS $/min
                            </th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-[var(--hairline)]">
                          {ttsRows.map(([modelId, stats]) => {
                            const isFastest = modelId === 'eleven_flash_v2_5';
                            const delta = abB.comparisons_vs_flash?.[modelId];
                            return (
                              <tr
                                key={modelId}
                                data-highlight={isFastest ? 'true' : undefined}
                                className={cn(
                                  'hover:bg-[var(--surface-inset)]',
                                  isFastest && 'bg-[var(--accent-subtle)]'
                                )}
                              >
                                <th scope="row" className="px-4 py-2.5 sm:px-6">
                                  <span className="font-mono font-semibold text-[var(--ink)]">
                                    {modelId}
                                  </span>
                                  <p className="font-mono text-xs font-normal text-[var(--ink-muted)]">
                                    {stats.endpoint}
                                  </p>
                                </th>
                                <td
                                  data-label="TTFB p50"
                                  className={cn(
                                    'px-3 py-2.5 text-right font-mono font-semibold',
                                    isFastest ? 'text-[var(--accent)]' : 'text-[var(--ink)]'
                                  )}
                                >
                                  {formatMs(stats.ttfb_ms.p50)}
                                </td>
                                <td
                                  data-label="TTFB p95"
                                  className="px-3 py-2.5 text-right font-mono"
                                >
                                  {formatMs(stats.ttfb_ms.p95)}
                                </td>
                                <td
                                  data-label="Delta vs. Flash"
                                  className="px-3 py-2.5 text-right font-mono text-[var(--ink-secondary)]"
                                >
                                  {isFastest
                                    ? 'Baseline'
                                    : delta
                                      ? `+${formatMs(delta.ttfb_p50_delta_ms)}`
                                      : '--'}
                                </td>
                                <td
                                  data-label="Total Synth p50"
                                  className="px-3 py-2.5 text-right font-mono"
                                >
                                  {formatMs(stats.total_ms.p50)}
                                </td>
                                <td
                                  data-label="Total Synth p95"
                                  className="px-3 py-2.5 text-right font-mono"
                                >
                                  {formatMs(stats.total_ms.p95)}
                                </td>
                                <td
                                  data-label="Audio Bytes"
                                  className="px-3 py-2.5 text-right font-mono"
                                >
                                  {stats.audio_bytes.total.toLocaleString('en-US')} B
                                </td>
                                <td
                                  data-label="TTS $/min"
                                  className={cn(
                                    'px-4 py-2.5 text-right font-mono sm:px-6',
                                    flashModel &&
                                      stats.tts_cost_per_minute_usd <=
                                        flashModel.tts_cost_per_minute_usd &&
                                      'font-semibold text-[var(--status-ok)]'
                                  )}
                                >
                                  {formatCostPerMin(stats.tts_cost_per_minute_usd)}
                                </td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}

                {/* Ablation C */}
                {abC && (
                  <div className="py-5">
                    <div className="flex flex-wrap items-start justify-between gap-3 px-4 pb-4 sm:px-6">
                      <div>
                        <h2
                          id="ablation-c-heading"
                          className="font-mono text-sm font-semibold text-[var(--ink)]"
                        >
                          Ablation C: Audio-In STT Accuracy &amp; Post-ASR RAG (n={abC.sample_count}
                          )
                        </h2>
                        <p className="mt-1 text-xs text-[var(--ink-secondary)]">
                          16kHz PCM WAV synthesized via {abC.tts_synthesis_model}, transcribed with
                          Deepgram {abC.stt_model} ({abC.stt_language}) over {abC.stt_transport}.
                        </p>
                      </div>

                      <Button
                        type="button"
                        variant="outline"
                        size="sm"
                        onClick={() => setDrawerScope('ablation-c')}
                      >
                        <SlidersHorizontal className="size-4" aria-hidden="true" />
                        <span>Inspect language &amp; term matrix</span>
                      </Button>
                    </div>

                    <div
                      tabIndex={0}
                      role="region"
                      aria-labelledby="ablation-c-heading"
                      className="table-region border-t border-[var(--hairline)]"
                    >
                      <table className="data-table data-table-stackable text-left text-xs">
                        <caption className="sr-only">
                          Deepgram Nova-3 Multi without versus with domain keyterms
                        </caption>
                        <thead>
                          <tr className="border-b border-[var(--hairline)] font-mono text-xs text-[var(--ink-muted)] uppercase">
                            <th scope="col" className="px-4 py-2.5 font-semibold sm:px-6">
                              Variant (REST /v1/listen)
                            </th>
                            <th scope="col" className="px-3 py-2.5 text-right font-semibold">
                              STT p50 / p95
                            </th>
                            <th scope="col" className="px-3 py-2.5 text-right font-semibold">
                              Norm. WER
                            </th>
                            <th scope="col" className="px-3 py-2.5 text-right font-semibold">
                              Norm. CER
                            </th>
                            <th scope="col" className="px-3 py-2.5 text-right font-semibold">
                              Domain Terms
                            </th>
                            <th scope="col" className="px-3 py-2.5 text-right font-semibold">
                              Clean Recall@5
                            </th>
                            <th scope="col" className="px-3 py-2.5 text-right font-semibold">
                              Post-ASR Recall@5
                            </th>
                            <th
                              scope="col"
                              className="px-4 py-2.5 text-right font-semibold sm:px-6"
                            >
                              Post-ASR MRR
                            </th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-[var(--hairline)]">
                          {(
                            [
                              {
                                key: 'without_keyterms',
                                label: 'Nova-3 Multi (Without Keyterms)',
                                v: abC.variants.without_keyterms,
                              },
                              {
                                key: 'with_keyterms',
                                label: `Nova-3 Multi (With ${abC.domain_keyterms.length} Domain Keyterms)`,
                                v: abC.variants.with_keyterms,
                              },
                            ] as const
                          ).map(({ key, label, v }) => (
                            <tr key={key} className="hover:bg-[var(--surface-inset)]">
                              <th
                                scope="row"
                                className="px-4 py-2.5 font-semibold text-[var(--ink)] sm:px-6"
                              >
                                {label}
                              </th>
                              <td
                                data-label="STT p50 / p95"
                                className="px-3 py-2.5 text-right font-mono"
                              >
                                {formatMs(v.stt_latency_ms.p50)} / {formatMs(v.stt_latency_ms.p95)}
                              </td>
                              <td
                                data-label="Norm. WER"
                                className="px-3 py-2.5 text-right font-mono"
                              >
                                {formatPct(v.wer)}
                              </td>
                              <td
                                data-label="Norm. CER"
                                className="px-3 py-2.5 text-right font-mono"
                              >
                                {formatPct(v.cer)}
                              </td>
                              <td
                                data-label="Domain Terms"
                                className="px-3 py-2.5 text-right font-mono"
                              >
                                {formatPct(v.domain_term_recognition_rate)} (
                                {v.domain_terms_matched}/{v.domain_terms_total})
                              </td>
                              <td
                                data-label="Clean Recall@5"
                                className="px-3 py-2.5 text-right font-mono"
                              >
                                {formatPct(abC.clean_text_retrieval.recall_at_5)}
                              </td>
                              <td
                                data-label="Post-ASR Recall@5"
                                className="px-3 py-2.5 text-right font-mono font-semibold text-[var(--status-ok)]"
                              >
                                {formatPct(v.post_asr_recall_at_5)}
                              </td>
                              <td
                                data-label="Post-ASR MRR"
                                className="px-4 py-2.5 text-right font-mono sm:px-6"
                              >
                                {v.post_asr_mrr?.toFixed(4) ?? '--'}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}
              </>
            )}
          </div>
        )}

        {activeTab === 'economics' && (
          <div
            role="tabpanel"
            aria-labelledby="bench-tab-economics"
            className="divide-y divide-[var(--hairline)]"
          >
            <div className="py-5">
              <div className="flex flex-wrap items-end justify-between gap-4 px-4 pb-4 sm:px-6">
                <div>
                  <h2
                    id="unit-cost-heading"
                    className="font-mono text-sm font-semibold text-[var(--ink)]"
                  >
                    Section D: Unit Economics (Published Vendor Pricing Math Only)
                  </h2>
                  <p className="mt-1 max-w-3xl text-xs text-[var(--ink-secondary)]">
                    Deterministic COGS via {data.unit_economics.assumptions.pricing_source} (
                    {data.unit_economics.assumptions.turns_per_minute} turns/min,{' '}
                    {data.unit_economics.assumptions.avg_input_tokens_per_turn} in /{' '}
                    {data.unit_economics.assumptions.avg_output_tokens_per_turn} out tokens,{' '}
                    {data.unit_economics.assumptions.avg_tts_chars_per_turn} TTS chars/turn).
                  </p>
                </div>

                <div className="flex flex-col gap-1.5">
                  <label
                    htmlFor="bench-monthly-volume"
                    className="font-mono text-xs font-semibold text-[var(--ink-secondary)]"
                  >
                    Projected volume
                  </label>
                  <select
                    id="bench-monthly-volume"
                    value={monthlyMinutes}
                    onChange={(e) => setMonthlyMinutes(Number(e.target.value))}
                    className="ui-target rounded-sm border border-[var(--control-border)] bg-[var(--surface)] px-3 font-mono text-xs text-[var(--ink)]"
                  >
                    <option value={1000}>1,000 min/mo</option>
                    <option value={10000}>10,000 min/mo</option>
                    <option value={50000}>50,000 min/mo</option>
                  </select>
                </div>
              </div>

              <div
                tabIndex={0}
                role="region"
                aria-labelledby="unit-cost-heading"
                className="table-region border-t border-[var(--hairline)]"
              >
                <table className="data-table data-table-stackable text-left text-xs">
                  <caption className="sr-only">
                    Published vendor unit-cost pricing table across 8 voice stacks
                  </caption>
                  <thead>
                    <tr className="border-b border-[var(--hairline)] font-mono text-xs text-[var(--ink-muted)] uppercase">
                      <th scope="col" className="px-4 py-2.5 font-semibold sm:px-6">
                        Voice Stack (LiveKit / Pipecat Parity)
                      </th>
                      <th scope="col" className="px-3 py-2.5 text-right font-semibold">
                        STT
                      </th>
                      <th scope="col" className="px-3 py-2.5 text-right font-semibold">
                        LLM
                      </th>
                      <th scope="col" className="px-3 py-2.5 text-right font-semibold">
                        TTS
                      </th>
                      <th scope="col" className="px-3 py-2.5 text-right font-semibold">
                        Runtime
                      </th>
                      <th scope="col" className="px-3 py-2.5 text-right font-semibold">
                        Blended $/min
                      </th>
                      <th scope="col" className="px-4 py-2.5 text-right font-semibold sm:px-6">
                        {monthlyMinutes.toLocaleString('en-US')} min/mo
                      </th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--hairline)]">
                    {sortedUnitConfigs.map((cfg, idx) => (
                      <tr
                        key={cfg.id}
                        data-highlight={idx === 0 ? 'true' : undefined}
                        className={cn(
                          'hover:bg-[var(--surface-inset)]',
                          idx === 0 && 'bg-[var(--accent-subtle)]'
                        )}
                      >
                        <th
                          scope="row"
                          className="px-4 py-2.5 font-semibold text-[var(--ink)] sm:px-6"
                        >
                          {cfg.asr_label.replace(' Multi', '')} · Gemini Flash ·{' '}
                          {cfg.tts_label.replace('ElevenLabs ', '')}
                        </th>
                        <td data-label="STT $/min" className="px-3 py-2.5 text-right font-mono">
                          ${cfg.cost_breakdown_per_minute_usd.stt.toFixed(4)}
                        </td>
                        <td data-label="LLM $/min" className="px-3 py-2.5 text-right font-mono">
                          ${cfg.cost_breakdown_per_minute_usd.llm.toFixed(6)}
                        </td>
                        <td data-label="TTS $/min" className="px-3 py-2.5 text-right font-mono">
                          ${cfg.cost_breakdown_per_minute_usd.tts.toFixed(4)}
                        </td>
                        <td data-label="Runtime $/min" className="px-3 py-2.5 text-right font-mono">
                          ${cfg.cost_breakdown_per_minute_usd.runtime.toFixed(4)}
                        </td>
                        <td
                          data-label="Blended $/min"
                          className={cn(
                            'px-3 py-2.5 text-right font-mono font-semibold',
                            idx === 0 ? 'text-[var(--accent)]' : 'text-[var(--ink)]'
                          )}
                        >
                          ${cfg.cost_per_minute_usd.toFixed(6)}
                        </td>
                        <td
                          data-label="Monthly Estimate"
                          className="px-4 py-2.5 text-right font-mono font-semibold sm:px-6"
                        >
                          {formatMonthly(cfg.cost_per_minute_usd, monthlyMinutes)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Framework Parity Boundary */}
            <div className="px-4 py-5 sm:px-6">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <h2 className="font-mono text-sm font-semibold text-[var(--ink)]">
                  Framework Decoupling Parity ({data.framework_parity.shared_core})
                </h2>
                <span className="font-mono text-xs font-semibold text-[var(--status-ok)]">
                  Zero Orchestrator Delta Claimed
                </span>
              </div>
              <p className="mt-1.5 text-sm leading-relaxed text-[var(--ink-secondary)]">
                {data.framework_parity.summary}
              </p>

              <dl className="mt-4 grid grid-cols-1 divide-y divide-[var(--hairline)] border-t border-[var(--hairline)] font-mono text-xs sm:grid-cols-3 sm:divide-x sm:divide-y-0">
                <div className="py-3 sm:pr-4">
                  <dt className="text-[var(--ink-muted)] uppercase">Primary Runtime</dt>
                  <dd className="mt-1 font-semibold text-[var(--ink)]">
                    {data.framework_parity.primary_runtime}
                  </dd>
                </div>
                <div className="py-3 sm:px-4">
                  <dt className="text-[var(--ink-muted)] uppercase">Pipecat Parity</dt>
                  <dd className="mt-1 font-semibold text-[var(--ink)]">
                    {data.framework_parity.parity_runtime}
                  </dd>
                </div>
                <div className="py-3 sm:pl-4">
                  <dt className="text-[var(--ink-muted)] uppercase">
                    Local RAG Smoke (n={data.local_rag_smoke.sample_count})
                  </dt>
                  <dd className="mt-1 font-semibold text-[var(--ink)] tabular-nums">
                    {formatMs(data.local_rag_smoke.rag_ms.p50, 2)} p50 ·{' '}
                    {formatPct(data.local_rag_smoke.clean_recall_at_5, 0)} Recall@5
                  </dd>
                </div>
              </dl>
            </div>
          </div>
        )}
      </section>

      {/* Progressive Disclosure Drawer for Sample / Term Details */}
      <DisclosureDrawer
        open={drawerScope !== null}
        title={
          drawerScope === 'ablation-a'
            ? 'Ablation A: Per-Query Measurements'
            : 'Ablation C: Language & Domain Term Breakdown'
        }
        subtitle={
          drawerScope === 'ablation-a' && abA
            ? `${abA.per_query.length} paired pre_turn vs. tool_call samples`
            : abC
              ? `${abC.target_domain_terms.length} domain keyterms across EN, HI, and Hinglish`
              : undefined
        }
        onClose={() => setDrawerScope(null)}
      >
        {drawerScope === 'ablation-a' && abA && (
          <ul className="divide-y divide-[var(--hairline)] border-t border-[var(--hairline)]">
            {abA.per_query.map((q) => (
              <li key={q.id} className="py-3">
                <div className="flex items-center justify-between gap-2 font-mono text-xs">
                  <span className="font-semibold text-[var(--ink)]">
                    {q.id} · {q.language}
                  </span>
                  <span className="text-[var(--ink-muted)]">{q.category}</span>
                </div>
                <div className="mt-1.5 grid grid-cols-2 gap-2 font-mono text-xs tabular-nums">
                  <span className="text-[var(--ink-secondary)]">
                    pre_turn: {formatMs(q.pre_turn.combined_ttft_ms)} ({q.pre_turn.status})
                  </span>
                  <span className="text-[var(--ink-secondary)]">
                    tool_call: {formatMs(q.tool_call.combined_ttft_ms)} ({q.tool_call.status})
                  </span>
                </div>
              </li>
            ))}
          </ul>
        )}

        {drawerScope === 'ablation-c' && abC && (
          <div className="flex flex-col gap-6">
            <div>
              <h3 className="font-mono text-xs font-semibold text-[var(--ink)] uppercase">
                WER / CER &amp; Recall by Language (With Keyterms)
              </h3>
              <table className="data-table mt-2 border-t border-[var(--hairline)] text-left text-xs">
                <thead>
                  <tr className="border-b border-[var(--hairline)] font-mono text-xs text-[var(--ink-muted)]">
                    <th scope="col" className="py-2 pr-2">
                      Lang (n)
                    </th>
                    <th scope="col" className="px-2 py-2 text-right">
                      WER
                    </th>
                    <th scope="col" className="px-2 py-2 text-right">
                      CER
                    </th>
                    <th scope="col" className="px-2 py-2 text-right">
                      Terms
                    </th>
                    <th scope="col" className="py-2 pl-2 text-right">
                      Post-ASR Recall@5
                    </th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--hairline)]">
                  {(['en', 'hi', 'hinglish'] as const).map((lang) => {
                    const s = abC.variants.with_keyterms.by_language[lang];
                    return (
                      <tr key={lang}>
                        <th scope="row" className="py-2 pr-2 font-mono font-semibold">
                          {lang} ({s?.count ?? 0})
                        </th>
                        <td className="px-2 py-2 text-right font-mono">{formatPct(s?.wer)}</td>
                        <td className="px-2 py-2 text-right font-mono">{formatPct(s?.cer)}</td>
                        <td className="px-2 py-2 text-right font-mono">
                          {s?.domain_terms_matched ?? 0}/{s?.domain_terms_total ?? 0}
                        </td>
                        <td className="py-2 pl-2 text-right font-mono font-semibold text-[var(--status-ok)]">
                          {formatPct(s?.post_asr_recall_at_5)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            <div>
              <h3 className="font-mono text-xs font-semibold text-[var(--ink)] uppercase">
                Domain-Term Recognition (Without vs. With Keyterms)
              </h3>
              <table className="data-table mt-2 border-t border-[var(--hairline)] text-left text-xs">
                <thead>
                  <tr className="border-b border-[var(--hairline)] font-mono text-xs text-[var(--ink-muted)]">
                    <th scope="col" className="py-2 pr-2">
                      Term
                    </th>
                    <th scope="col" className="px-2 py-2 text-right">
                      No Keyterms
                    </th>
                    <th scope="col" className="py-2 pl-2 text-right">
                      With Keyterms
                    </th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--hairline)]">
                  {abC.target_domain_terms.map((term) => {
                    const wo = abC.variants.without_keyterms.by_term[term];
                    const wi = abC.variants.with_keyterms.by_term[term];
                    return (
                      <tr key={term}>
                        <th scope="row" className="py-2 pr-2 font-mono font-semibold">
                          {term}
                        </th>
                        <td className="px-2 py-2 text-right font-mono">
                          {wo ? `${wo.matched}/${wo.total} (${formatPct(wo.rate, 0)})` : '--'}
                        </td>
                        <td className="py-2 pl-2 text-right font-mono">
                          {wi ? `${wi.matched}/${wi.total} (${formatPct(wi.rate, 0)})` : '--'}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </DisclosureDrawer>
    </main>
  );
}
