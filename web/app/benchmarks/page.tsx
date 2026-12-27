import {
  AlertTriangle,
  AudioLines,
  CheckCircle2,
  Clock,
  Cpu,
  DollarSign,
  GitCompareArrows,
  Layers,
  Mic,
  Volume2,
  Zap,
} from 'lucide-react';
import { getBenchmarksData } from '@/lib/dashboard-data';
import { cn } from '@/lib/shadcn/utils';

export const dynamic = 'force-static';

function formatMs(ms: number | null | undefined, digits = 1): string {
  if (ms === null || ms === undefined || Number.isNaN(ms)) return '—';
  return `${ms.toFixed(digits)} ms`;
}

function formatPct(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '—';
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

export default async function BenchmarksPage() {
  const data = await getBenchmarksData();
  const abA = data.measured_latency?.ablation_a_pre_turn_vs_tool_call ?? null;
  const abB = data.measured_latency?.ablation_b_elevenlabs_tts_ttfb ?? null;
  const abC = data.measured_latency?.ablation_c_stt_accuracy_and_rag ?? null;

  const flashModel = abB?.models.eleven_flash_v2_5 ?? null;
  const turboV25Model = abB?.models.eleven_turbo_v2_5 ?? null;
  const v4TurboModel = abB?.models.eleven_v4_turbo ?? null;
  const v4Model = abB?.models.eleven_v4 ?? null;
  const ttsRows = abB
    ? (
        [
          ['eleven_flash_v2_5', flashModel],
          ['eleven_turbo_v2_5', turboV25Model],
          ['eleven_v4_turbo', v4TurboModel],
          ['eleven_v4', v4Model],
        ] as const
      ).flatMap(([modelId, stats]) => (stats ? ([[modelId, stats]] as const) : []))
    : [];

  const sortedUnitConfigs = [...data.unit_economics.configurations].sort(
    (a, b) => a.cost_per_minute_usd - b.cost_per_minute_usd
  );
  const costFloor = sortedUnitConfigs[0];

  return (
    <main className="mx-auto flex w-full max-w-7xl flex-col gap-6 px-4 py-6 sm:px-6 sm:py-8">
      {/* Header */}
      <header className="border-border bg-card flex flex-wrap items-start justify-between gap-4 rounded-2xl border p-6">
        <div>
          <span className="border-primary/30 bg-primary/10 text-primary inline-flex items-center gap-1.5 rounded-full border px-3 py-1 font-mono text-[11px] font-medium">
            <Layers className="size-3.5" aria-hidden="true" />
            Measured Voice RAG Ablations &amp; Unit Economics
          </span>
          <h1 className="mt-3 text-2xl font-semibold tracking-tight sm:text-3xl">
            Live Voice Pipeline Benchmarks
          </h1>
          <p className="text-muted-foreground mt-1.5 max-w-3xl text-sm leading-relaxed">
            Zero synthetic constants or extrapolated deltas. Three live-API ablations across{' '}
            <code className="font-mono text-xs">{data.knowledge_pack}</code> (
            <code className="font-mono text-xs">{data.rag_embedder}</code>) separated cleanly from
            published vendor pricing math.
          </p>
        </div>

        <div className="border-border bg-background/70 flex flex-col gap-1 rounded-xl border px-3.5 py-2.5 font-mono text-[11px]">
          <span className="text-muted-foreground">
            Mode: <strong className="text-foreground uppercase">{data.mode}</strong>
          </span>
          <span className="text-muted-foreground">
            Schema: <strong className="text-foreground">v{data.schema_version}</strong>
          </span>
          <span className="text-muted-foreground">
            Generated: <strong className="text-foreground">{data.generated_at.slice(0, 10)}</strong>
          </span>
        </div>
      </header>

      {/* Top KPI Cards */}
      <section
        aria-label="Measured ablation key indicators"
        className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4"
      >
        <div className="border-border bg-card rounded-xl border p-4">
          <div className="text-muted-foreground flex items-center justify-between font-mono text-[11px] uppercase">
            <span>Pre-Turn Savings (Paired)</span>
            <Zap className="text-primary size-4" aria-hidden="true" />
          </div>
          <p className="mt-2 font-mono text-2xl font-bold">
            {abA ? formatMs(abA.paired_comparison.savings_tool_call_minus_pre_turn.p50_ms) : '—'}
          </p>
          <p className="text-muted-foreground mt-1 text-xs">
            {abA
              ? `${abA.paired_comparison.savings_tool_call_minus_pre_turn.p50_pct?.toFixed(1) ?? '—'}% p50 reduction (${abA.paired_comparison.paired_count} matched pairs)`
              : 'Offline pricing-only mode'}
          </p>
        </div>

        <div className="border-border bg-card rounded-xl border p-4">
          <div className="text-muted-foreground flex items-center justify-between font-mono text-[11px] uppercase">
            <span>Flash vs. v4 Turbo vs. v4</span>
            <Volume2 className="size-4 text-cyan-400" aria-hidden="true" />
          </div>
          <p className="mt-2 font-mono text-2xl font-bold">
            {flashModel ? formatMs(flashModel.ttfb_ms.p50) : '—'}{' '}
            <span className="text-muted-foreground text-base font-normal">
              / {v4TurboModel ? formatMs(v4TurboModel.ttfb_ms.p50) : '—'} /{' '}
              {v4Model ? formatMs(v4Model.ttfb_ms.p50) : '—'}
            </span>
          </p>
          <p className="text-muted-foreground mt-1 text-xs">
            {abB && v4TurboModel
              ? `v4_turbo adds +${formatMs(abB.comparisons_vs_flash?.eleven_v4_turbo?.ttfb_p50_delta_ms)} vs flash (vs +${formatMs(abB.comparison_v4_minus_flash.ttfb_p50_delta_ms)} for v4)`
              : 'Measured ElevenLabs streaming TTFB'}
          </p>
        </div>

        <div className="border-border bg-card rounded-xl border p-4">
          <div className="text-muted-foreground flex items-center justify-between font-mono text-[11px] uppercase">
            <span>Post-ASR Recall@5</span>
            <Mic className="size-4 text-emerald-400" aria-hidden="true" />
          </div>
          <p className="mt-2 font-mono text-2xl font-bold text-emerald-400">
            {abC ? formatPct(abC.variants.with_keyterms.post_asr_recall_at_5) : '—'}
          </p>
          <p className="text-muted-foreground mt-1 text-xs">
            {abC
              ? `Clean ${formatPct(abC.clean_text_retrieval.recall_at_5)} · MRR ${abC.variants.with_keyterms.post_asr_mrr?.toFixed(3) ?? '—'} (n=${abC.sample_count})`
              : 'Clean vs. Deepgram Nova-3 Multi'}
          </p>
        </div>

        <div className="border-border bg-card rounded-xl border p-4">
          <div className="text-muted-foreground flex items-center justify-between font-mono text-[11px] uppercase">
            <span>Published Cost Floor</span>
            <DollarSign className="size-4 text-emerald-400" aria-hidden="true" />
          </div>
          <p className="mt-2 font-mono text-2xl font-bold text-emerald-400">
            {costFloor ? `${formatCostPerMin(costFloor.cost_per_minute_usd)}/min` : '—'}
          </p>
          <p className="text-muted-foreground mt-1 text-xs">
            {costFloor
              ? `${formatMonthly(costFloor.cost_per_minute_usd, 10_000)}/10k min (pricing math only)`
              : 'DEFAULT_PRICING'}
          </p>
        </div>
      </section>

      {!data.measured_latency ? (
        <section className="border-border bg-card rounded-xl border p-6">
          <h2 className="font-mono text-sm font-semibold uppercase">
            Offline Pricing-Only Mode Active
          </h2>
          <p className="text-muted-foreground mt-2 text-sm">
            <code>docs/benchmarks.json</code> was generated in{' '}
            <code className="font-mono text-xs">{data.mode}</code> mode with{' '}
            <code className="font-mono text-xs">measured_latency: null</code>. Run{' '}
            <code className="font-mono text-xs">
              uv run --project packages/rag_core python eval/run_audio_bench.py --mode measured
            </code>{' '}
            to populate live API measurements.
          </p>
        </section>
      ) : (
        <>
          {/* Ablation A */}
          {abA && (
            <section className="border-border bg-card flex flex-col gap-4 rounded-xl border p-5 sm:p-6">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div>
                  <h2
                    id="ablation-a-heading"
                    className="flex items-center gap-2 font-mono text-xs font-semibold tracking-wider uppercase"
                  >
                    <Clock className="text-primary size-4" aria-hidden="true" />
                    Ablation A — Pre-Turn RAG vs. Tool-Call RAG Latency ({abA.model})
                  </h2>
                  <p className="text-muted-foreground mt-1 text-xs">
                    Single-hop context injection (<code>pre_turn</code>) vs. two-hop function
                    declaration round-trip (<code>tool_call</code>) across {abA.sample_count}{' '}
                    bilingual queries (6 EN, 5 HI, 4 Hinglish).
                  </p>
                </div>

                {(abA.pre_turn.error_count > 0 || abA.tool_call.error_count > 0) && (
                  <div className="inline-flex items-center gap-1.5 rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-1.5 font-mono text-[11px] text-amber-200">
                    <AlertTriangle className="size-3.5 shrink-0" aria-hidden="true" />
                    <span>
                      Free-tier 500 RPD quota hit mid-run: pre_turn {abA.pre_turn.success_count}/
                      {abA.sample_count}, tool_call {abA.tool_call.success_count}/{abA.sample_count}{' '}
                      ({abA.paired_comparison.paired_count} matched EN pairs; errors unfabricated)
                    </span>
                  </div>
                )}
              </div>

              <div
                tabIndex={0}
                role="region"
                aria-labelledby="ablation-a-heading"
                className="table-region"
              >
                <table className="data-table data-table-stackable text-left text-xs">
                  <caption className="sr-only">
                    Pre-Turn RAG versus Tool-Call RAG latency metrics in milliseconds
                  </caption>
                  <thead>
                    <tr className="border-border text-muted-foreground border-b font-mono text-[10px] uppercase">
                      <th scope="col" className="px-4 py-2.5 font-medium">
                        Configuration / Cohort
                      </th>
                      <th scope="col" className="px-3 py-2.5 text-right font-medium">
                        Success / N
                      </th>
                      <th scope="col" className="px-3 py-2.5 text-right font-medium">
                        Hop 1 / Decision
                      </th>
                      <th scope="col" className="px-3 py-2.5 text-right font-medium">
                        RAG p50
                      </th>
                      <th scope="col" className="px-3 py-2.5 text-right font-medium">
                        Answer TTFT p50
                      </th>
                      <th scope="col" className="px-3 py-2.5 text-right font-medium">
                        Combined p50
                      </th>
                      <th scope="col" className="px-3 py-2.5 text-right font-medium">
                        Combined p95
                      </th>
                      <th scope="col" className="px-4 py-2.5 text-right font-medium">
                        Combined Mean
                      </th>
                    </tr>
                  </thead>
                  <tbody className="divide-border/60 divide-y">
                    <tr className="bg-primary/5 hover:bg-muted/30 transition-colors">
                      <th scope="row" className="px-4 py-2.5 font-semibold">
                        pre_turn (Matched Pairs, n={abA.paired_comparison.paired_count})
                      </th>
                      <td data-label="Success / N" className="px-3 py-2.5 text-right font-mono">
                        {abA.paired_comparison.paired_count}/{abA.paired_comparison.paired_count}
                      </td>
                      <td
                        data-label="Hop 1 / Decision"
                        className="text-muted-foreground px-3 py-2.5 text-right font-mono"
                      >
                        0.0 ms (skipped)
                      </td>
                      <td data-label="RAG p50" className="px-3 py-2.5 text-right font-mono">
                        {formatMs(abA.pre_turn.rag_ms.p50)}
                      </td>
                      <td data-label="Answer TTFT p50" className="px-3 py-2.5 text-right font-mono">
                        {formatMs(abA.pre_turn.llm_ttft_ms.p50)}
                      </td>
                      <td
                        data-label="Combined p50"
                        className="text-primary px-3 py-2.5 text-right font-mono font-semibold"
                      >
                        {formatMs(abA.paired_comparison.pre_turn_combined_ttft_ms.p50)}
                      </td>
                      <td data-label="Combined p95" className="px-3 py-2.5 text-right font-mono">
                        {formatMs(abA.paired_comparison.pre_turn_combined_ttft_ms.p95)}
                      </td>
                      <td data-label="Combined Mean" className="px-4 py-2.5 text-right font-mono">
                        {formatMs(abA.paired_comparison.pre_turn_combined_ttft_ms.mean)}
                      </td>
                    </tr>

                    <tr className="hover:bg-muted/30 transition-colors">
                      <th scope="row" className="px-4 py-2.5 font-medium">
                        tool_call (Matched Pairs, n={abA.paired_comparison.paired_count},{' '}
                        {formatPct(abA.tool_call.tool_invocation_rate, 0)} invoked)
                      </th>
                      <td data-label="Success / N" className="px-3 py-2.5 text-right font-mono">
                        {abA.tool_call.success_count}/{abA.sample_count}
                      </td>
                      <td
                        data-label="Hop 1 / Decision"
                        className="px-3 py-2.5 text-right font-mono"
                      >
                        {formatMs(abA.tool_call.tool_decision_ms.p50)}
                      </td>
                      <td data-label="RAG p50" className="px-3 py-2.5 text-right font-mono">
                        {formatMs(abA.tool_call.rag_ms.p50)}
                      </td>
                      <td data-label="Answer TTFT p50" className="px-3 py-2.5 text-right font-mono">
                        {formatMs(abA.tool_call.answer_ttft_ms.p50)}
                      </td>
                      <td data-label="Combined p50" className="px-3 py-2.5 text-right font-mono">
                        {formatMs(abA.paired_comparison.tool_call_combined_ttft_ms.p50)}
                      </td>
                      <td data-label="Combined p95" className="px-3 py-2.5 text-right font-mono">
                        {formatMs(abA.paired_comparison.tool_call_combined_ttft_ms.p95)}
                      </td>
                      <td data-label="Combined Mean" className="px-4 py-2.5 text-right font-mono">
                        {formatMs(abA.paired_comparison.tool_call_combined_ttft_ms.mean)}
                      </td>
                    </tr>

                    <tr className="hover:bg-muted/30 transition-colors">
                      <th scope="row" className="px-4 py-2.5 font-medium">
                        pre_turn (All Completed incl. Rate-Throttled Tail)
                      </th>
                      <td data-label="Success / N" className="px-3 py-2.5 text-right font-mono">
                        {abA.pre_turn.success_count}/{abA.sample_count}
                      </td>
                      <td
                        data-label="Hop 1 / Decision"
                        className="text-muted-foreground px-3 py-2.5 text-right font-mono"
                      >
                        0.0 ms
                      </td>
                      <td data-label="RAG p50" className="px-3 py-2.5 text-right font-mono">
                        {formatMs(abA.pre_turn.rag_ms.p50)}
                      </td>
                      <td data-label="Answer TTFT p50" className="px-3 py-2.5 text-right font-mono">
                        {formatMs(abA.pre_turn.llm_ttft_ms.p50)}
                      </td>
                      <td data-label="Combined p50" className="px-3 py-2.5 text-right font-mono">
                        {formatMs(abA.pre_turn.combined_ttft_ms.p50)}
                      </td>
                      <td
                        data-label="Combined p95"
                        className="px-3 py-2.5 text-right font-mono text-amber-300"
                      >
                        {formatMs(abA.pre_turn.combined_ttft_ms.p95)}
                      </td>
                      <td data-label="Combined Mean" className="px-4 py-2.5 text-right font-mono">
                        {formatMs(abA.pre_turn.combined_ttft_ms.mean)}
                      </td>
                    </tr>
                  </tbody>
                </table>
              </div>

              <div className="border-border/80 bg-background/50 flex flex-wrap items-center justify-between gap-3 rounded-lg border px-4 py-2.5 text-xs">
                <span>
                  Matched-pair savings (<code>tool_call - pre_turn</code>, n=
                  {abA.paired_comparison.paired_count}):{' '}
                  <strong className="text-primary font-mono">
                    {formatMs(abA.paired_comparison.savings_tool_call_minus_pre_turn.p50_ms)} (
                    {abA.paired_comparison.savings_tool_call_minus_pre_turn.p50_pct?.toFixed(2)}%
                    p50)
                  </strong>{' '}
                  · p95{' '}
                  <strong className="font-mono">
                    {formatMs(abA.paired_comparison.savings_tool_call_minus_pre_turn.p95_ms)} (
                    {abA.paired_comparison.savings_tool_call_minus_pre_turn.p95_pct?.toFixed(2)}%)
                  </strong>{' '}
                  · mean{' '}
                  <strong className="font-mono">
                    {formatMs(abA.paired_comparison.savings_tool_call_minus_pre_turn.mean_ms)} (
                    {abA.paired_comparison.savings_tool_call_minus_pre_turn.mean_pct?.toFixed(2)}%)
                  </strong>
                </span>
                <span className="text-muted-foreground font-mono text-[11px]">
                  Tool invocations: {abA.tool_call.tool_invocations_count}/
                  {abA.tool_call.success_count}
                </span>
              </div>
            </section>
          )}

          {/* Ablation B */}
          {abB && ttsRows.length > 0 && (
            <section className="border-border bg-card flex flex-col gap-4 rounded-xl border p-5 sm:p-6">
              <div>
                <h2
                  id="ablation-b-heading"
                  className="flex items-center gap-2 font-mono text-xs font-semibold tracking-wider uppercase"
                >
                  <Volume2 className="size-4 text-cyan-400" aria-hidden="true" />
                  Ablation B — ElevenLabs Streaming TTS TTFB ({ttsRows.length} Models · Alexandra ·
                  n={abB.sample_count})
                </h2>
                <p className="text-muted-foreground mt-1 text-xs">
                  Rotated alternating live streaming requests with warmup excluded (format{' '}
                  <code>{abB.output_format}</code>, voice <code>{abB.voice_id}</code>).
                </p>
              </div>

              <div
                tabIndex={0}
                role="region"
                aria-labelledby="ablation-b-heading"
                className="table-region"
              >
                <table className="data-table data-table-stackable text-left text-xs">
                  <caption className="sr-only">
                    ElevenLabs Flash v2.5, Turbo v2.5, v4 Turbo, and v4 streaming TTS latency and
                    published cost
                  </caption>
                  <thead>
                    <tr className="border-border text-muted-foreground border-b font-mono text-[10px] uppercase">
                      <th scope="col" className="px-4 py-2.5 font-medium">
                        Model (Endpoint)
                      </th>
                      <th scope="col" className="px-3 py-2.5 text-right font-medium">
                        TTFB p50
                      </th>
                      <th scope="col" className="px-3 py-2.5 text-right font-medium">
                        TTFB p95
                      </th>
                      <th scope="col" className="px-3 py-2.5 text-right font-medium">
                        Delta vs. Flash
                      </th>
                      <th scope="col" className="px-3 py-2.5 text-right font-medium">
                        Total Synth p50
                      </th>
                      <th scope="col" className="px-3 py-2.5 text-right font-medium">
                        Total Synth p95
                      </th>
                      <th scope="col" className="px-3 py-2.5 text-right font-medium">
                        Audio Bytes
                      </th>
                      <th scope="col" className="px-4 py-2.5 text-right font-medium">
                        TTS $/min
                      </th>
                    </tr>
                  </thead>
                  <tbody className="divide-border/60 divide-y">
                    {ttsRows.map(([modelId, stats]) => {
                      const isFastest = modelId === 'eleven_flash_v2_5';
                      const isMiddleV4 = modelId === 'eleven_v4_turbo';
                      const delta = abB.comparisons_vs_flash?.[modelId];
                      return (
                        <tr
                          key={modelId}
                          className={cn(
                            'hover:bg-muted/30 transition-colors',
                            isFastest && 'bg-primary/5'
                          )}
                        >
                          <th scope="row" className="px-4 py-2.5 font-medium">
                            <div>
                              <span className="font-mono font-semibold">{modelId}</span>
                              <p className="text-muted-foreground font-mono text-[10px] font-normal">
                                {stats.endpoint}
                              </p>
                            </div>
                          </th>
                          <td
                            data-label="TTFB p50"
                            className={cn(
                              'px-3 py-2.5 text-right font-mono font-semibold',
                              isFastest
                                ? 'text-primary'
                                : isMiddleV4
                                  ? 'text-cyan-300'
                                  : modelId === 'eleven_v4'
                                    ? 'text-amber-300'
                                    : ''
                            )}
                          >
                            {formatMs(stats.ttfb_ms.p50)}
                          </td>
                          <td data-label="TTFB p95" className="px-3 py-2.5 text-right font-mono">
                            {formatMs(stats.ttfb_ms.p95)}
                          </td>
                          <td
                            data-label="Delta vs. Flash"
                            className="text-muted-foreground px-3 py-2.5 text-right font-mono"
                          >
                            {isFastest
                              ? 'Baseline'
                              : delta
                                ? `+${formatMs(delta.ttfb_p50_delta_ms)}`
                                : '—'}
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
                          <td data-label="Audio Bytes" className="px-3 py-2.5 text-right font-mono">
                            {stats.audio_bytes.total.toLocaleString('en-US')} B
                          </td>
                          <td
                            data-label="TTS $/min"
                            className={cn(
                              'px-4 py-2.5 text-right font-mono',
                              flashModel &&
                                stats.tts_cost_per_minute_usd <=
                                  flashModel.tts_cost_per_minute_usd &&
                                'font-semibold text-emerald-400'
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

              <div className="border-border/80 bg-background/50 flex flex-wrap items-center justify-between gap-2 rounded-lg border px-4 py-2.5 text-xs">
                <span>
                  <code>eleven_v4_turbo</code> vs. <code>eleven_v4</code>: cuts p50 TTFB by{' '}
                  <strong className="font-mono text-cyan-300">
                    {v4Model && v4TurboModel && v4Model.ttfb_ms.p50 && v4TurboModel.ttfb_ms.p50
                      ? `${(v4Model.ttfb_ms.p50 - v4TurboModel.ttfb_ms.p50).toFixed(1)} ms`
                      : '—'}
                  </strong>{' '}
                  while keeping v4 dialogue prosody and 129-language support
                </span>
                <span className="font-mono text-[11px] text-emerald-400">
                  Flash / Turbo v2.5 / v4 Turbo TTS:{' '}
                  {flashModel ? `${formatCostPerMin(flashModel.tts_cost_per_minute_usd)}/min` : '—'}{' '}
                  (vs. {v4Model ? `${formatCostPerMin(v4Model.tts_cost_per_minute_usd)}/min` : '—'}{' '}
                  for v4)
                </span>
              </div>
            </section>
          )}

          {/* Ablation C */}
          {abC && (
            <section className="border-border bg-card flex flex-col gap-5 rounded-xl border p-5 sm:p-6">
              <div>
                <h2
                  id="ablation-c-heading"
                  className="flex items-center gap-2 font-mono text-xs font-semibold tracking-wider uppercase"
                >
                  <AudioLines className="size-4 text-emerald-400" aria-hidden="true" />
                  Ablation C — End-to-End Audio-In STT Accuracy &amp; Post-ASR RAG Degradation (n=
                  {abC.sample_count})
                </h2>
                <p className="text-muted-foreground mt-1 text-xs">
                  16kHz PCM WAV clips synthesized via <code>{abC.tts_synthesis_model}</code> (
                  {abC.tts_voice_label}), transcribed with Deepgram{' '}
                  <code>
                    {abC.stt_model} ({abC.stt_language})
                  </code>{' '}
                  over <code>{abC.stt_transport}</code>. {abC.hinglish_script_note}
                </p>
              </div>

              {/* Variant summary */}
              <div
                tabIndex={0}
                role="region"
                aria-labelledby="ablation-c-heading"
                className="table-region"
              >
                <table className="data-table data-table-stackable text-left text-xs">
                  <caption className="sr-only">
                    Deepgram Nova-3 Multi without versus with domain keyterms: latency, WER, CER,
                    domain-term recognition, and post-ASR Recall@5
                  </caption>
                  <thead>
                    <tr className="border-border text-muted-foreground border-b font-mono text-[10px] uppercase">
                      <th scope="col" className="px-4 py-2.5 font-medium">
                        Variant (REST /v1/listen)
                      </th>
                      <th scope="col" className="px-3 py-2.5 text-right font-medium">
                        STT p50 / p95
                      </th>
                      <th scope="col" className="px-3 py-2.5 text-right font-medium">
                        Norm. WER
                      </th>
                      <th scope="col" className="px-3 py-2.5 text-right font-medium">
                        Norm. CER
                      </th>
                      <th scope="col" className="px-3 py-2.5 text-right font-medium">
                        Domain Terms
                      </th>
                      <th scope="col" className="px-3 py-2.5 text-right font-medium">
                        Clean Recall@5
                      </th>
                      <th scope="col" className="px-3 py-2.5 text-right font-medium">
                        Post-ASR Recall@5
                      </th>
                      <th scope="col" className="px-4 py-2.5 text-right font-medium">
                        Post-ASR MRR
                      </th>
                    </tr>
                  </thead>
                  <tbody className="divide-border/60 divide-y">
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
                      <tr key={key} className="hover:bg-muted/30 transition-colors">
                        <th scope="row" className="px-4 py-2.5 font-medium">
                          {label}
                        </th>
                        <td data-label="STT p50 / p95" className="px-3 py-2.5 text-right font-mono">
                          {formatMs(v.stt_latency_ms.p50)} / {formatMs(v.stt_latency_ms.p95)}
                        </td>
                        <td data-label="Norm. WER" className="px-3 py-2.5 text-right font-mono">
                          {formatPct(v.wer)}
                        </td>
                        <td data-label="Norm. CER" className="px-3 py-2.5 text-right font-mono">
                          {formatPct(v.cer)}
                        </td>
                        <td data-label="Domain Terms" className="px-3 py-2.5 text-right font-mono">
                          {formatPct(v.domain_term_recognition_rate)} ({v.domain_terms_matched}/
                          {v.domain_terms_total})
                        </td>
                        <td
                          data-label="Clean Recall@5"
                          className="px-3 py-2.5 text-right font-mono"
                        >
                          {formatPct(abC.clean_text_retrieval.recall_at_5)}
                        </td>
                        <td
                          data-label="Post-ASR Recall@5"
                          className="px-3 py-2.5 text-right font-mono font-semibold text-emerald-400"
                        >
                          {formatPct(v.post_asr_recall_at_5)}
                        </td>
                        <td data-label="Post-ASR MRR" className="px-4 py-2.5 text-right font-mono">
                          {v.post_asr_mrr?.toFixed(4) ?? '—'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {/* Language breakdown + Per-Term breakdown */}
              <div className="grid gap-4 lg:grid-cols-2">
                <div className="border-border/80 rounded-lg border">
                  <div className="border-border/80 border-b px-4 py-2.5">
                    <h3
                      id="ablation-c-lang-heading"
                      className="font-mono text-[11px] font-semibold uppercase"
                    >
                      WER / CER &amp; Recall by Language (With Keyterms)
                    </h3>
                  </div>
                  <div
                    tabIndex={0}
                    role="region"
                    aria-labelledby="ablation-c-lang-heading"
                    className="table-region"
                  >
                    <table className="data-table text-left text-xs">
                      <caption className="sr-only">
                        STT WER, CER, domain term rate, and Post-ASR Recall@5 by language
                      </caption>
                      <thead>
                        <tr className="border-border text-muted-foreground border-b font-mono text-[10px] uppercase">
                          <th scope="col" className="px-4 py-2 font-medium">
                            Lang (n)
                          </th>
                          <th scope="col" className="px-3 py-2 text-right font-medium">
                            WER
                          </th>
                          <th scope="col" className="px-3 py-2 text-right font-medium">
                            CER
                          </th>
                          <th scope="col" className="px-3 py-2 text-right font-medium">
                            Terms
                          </th>
                          <th scope="col" className="px-4 py-2 text-right font-medium">
                            Post-ASR Recall@5
                          </th>
                        </tr>
                      </thead>
                      <tbody className="divide-border/60 divide-y">
                        {(['en', 'hi', 'hinglish'] as const).map((lang) => {
                          const s = abC.variants.with_keyterms.by_language[lang];
                          return (
                            <tr key={lang} className="hover:bg-muted/30 transition-colors">
                              <th scope="row" className="px-4 py-2 font-mono font-medium">
                                {lang} ({s?.count ?? 0})
                              </th>
                              <td className="px-3 py-2 text-right font-mono">
                                {formatPct(s?.wer)}
                              </td>
                              <td className="px-3 py-2 text-right font-mono">
                                {formatPct(s?.cer)}
                              </td>
                              <td className="px-3 py-2 text-right font-mono">
                                {s?.domain_terms_matched ?? 0}/{s?.domain_terms_total ?? 0} (
                                {formatPct(s?.domain_term_recognition_rate, 0)})
                              </td>
                              <td className="px-4 py-2 text-right font-mono text-emerald-400">
                                {formatPct(s?.post_asr_recall_at_5)}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>

                <div className="border-border/80 rounded-lg border">
                  <div className="border-border/80 border-b px-4 py-2.5">
                    <h3
                      id="ablation-c-terms-heading"
                      className="font-mono text-[11px] font-semibold uppercase"
                    >
                      Domain-Term Recognition (Without vs. With Keyterms)
                    </h3>
                  </div>
                  <div
                    tabIndex={0}
                    role="region"
                    aria-labelledby="ablation-c-terms-heading"
                    className="table-region"
                  >
                    <table className="data-table text-left text-xs">
                      <caption className="sr-only">
                        Per-term ASR recognition rates without versus with domain keyterms
                      </caption>
                      <thead>
                        <tr className="border-border text-muted-foreground border-b font-mono text-[10px] uppercase">
                          <th scope="col" className="px-4 py-2 font-medium">
                            Domain Term
                          </th>
                          <th scope="col" className="px-3 py-2 text-right font-medium">
                            No Keyterms
                          </th>
                          <th scope="col" className="px-4 py-2 text-right font-medium">
                            With Keyterms
                          </th>
                        </tr>
                      </thead>
                      <tbody className="divide-border/60 divide-y">
                        {abC.target_domain_terms.map((term) => {
                          const wo = abC.variants.without_keyterms.by_term[term];
                          const wi = abC.variants.with_keyterms.by_term[term];
                          return (
                            <tr key={term} className="hover:bg-muted/30 transition-colors">
                              <th scope="row" className="px-4 py-2 font-mono font-medium">
                                {term}
                              </th>
                              <td className="px-3 py-2 text-right font-mono">
                                {wo ? `${wo.matched}/${wo.total} (${formatPct(wo.rate, 0)})` : '—'}
                              </td>
                              <td className="px-4 py-2 text-right font-mono">
                                {wi ? `${wi.matched}/${wi.total} (${formatPct(wi.rate, 0)})` : '—'}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>
            </section>
          )}
        </>
      )}

      {/* Section D — Transparent Unit Economics & Framework Parity */}
      <section className="border-border bg-card rounded-xl border">
        <div className="border-border/80 flex flex-wrap items-start justify-between gap-3 border-b px-4 py-3.5 sm:px-6">
          <div>
            <h2
              id="unit-cost-heading"
              className="font-mono text-xs font-semibold tracking-wider uppercase"
            >
              Section D — Unit Economics (Published Vendor Pricing Math Only)
            </h2>
            <p className="text-muted-foreground mt-1 text-xs">
              Deterministic COGS math via{' '}
              <code>{data.unit_economics.assumptions.pricing_source}</code> (
              {data.unit_economics.assumptions.turns_per_minute} turns/min,{' '}
              {data.unit_economics.assumptions.avg_input_tokens_per_turn} in /{' '}
              {data.unit_economics.assumptions.avg_output_tokens_per_turn} out tokens,{' '}
              {data.unit_economics.assumptions.avg_tts_chars_per_turn} TTS chars/turn). Contains no
              measured or extrapolated latency numbers.
            </p>
          </div>
          <span className="border-border bg-background rounded-full border px-2.5 py-1 font-mono text-[10px] uppercase">
            Pricing Math Only
          </span>
        </div>

        <div
          tabIndex={0}
          role="region"
          aria-labelledby="unit-cost-heading"
          className="table-region"
        >
          <table className="data-table data-table-stackable text-left text-xs">
            <caption className="sr-only">
              Published vendor unit-cost pricing table at 1,000 and 10,000 minutes per month
            </caption>
            <thead>
              <tr className="border-border text-muted-foreground border-b font-mono text-[10px] uppercase">
                <th scope="col" className="px-4 py-2.5 font-medium sm:px-6">
                  Voice Stack (LiveKit / Pipecat Parity)
                </th>
                <th scope="col" className="px-3 py-2.5 text-right font-medium">
                  STT
                </th>
                <th scope="col" className="px-3 py-2.5 text-right font-medium">
                  LLM
                </th>
                <th scope="col" className="px-3 py-2.5 text-right font-medium">
                  TTS
                </th>
                <th scope="col" className="px-3 py-2.5 text-right font-medium">
                  Runtime
                </th>
                <th scope="col" className="px-3 py-2.5 text-right font-medium">
                  Blended $/min
                </th>
                <th scope="col" className="px-3 py-2.5 text-right font-medium">
                  1,000 min/mo
                </th>
                <th scope="col" className="px-4 py-2.5 text-right font-medium sm:px-6">
                  10,000 min/mo
                </th>
              </tr>
            </thead>
            <tbody className="divide-border/60 divide-y">
              {sortedUnitConfigs.map((cfg, idx) => (
                <tr
                  key={cfg.id}
                  className={cn('hover:bg-muted/30 transition-colors', idx === 0 && 'bg-primary/5')}
                >
                  <th scope="row" className="px-4 py-2.5 font-medium sm:px-6">
                    <span>
                      {cfg.asr_label.replace(' Multi', '')} · Gemini Flash ·{' '}
                      {cfg.tts_label.replace('ElevenLabs ', '')}
                    </span>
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
                      idx === 0 && 'text-emerald-400'
                    )}
                  >
                    ${cfg.cost_per_minute_usd.toFixed(6)}
                  </td>
                  <td data-label="1,000 min/mo" className="px-3 py-2.5 text-right font-mono">
                    ${cfg.monthly_1000_min_usd.toFixed(2)}
                  </td>
                  <td
                    data-label="10,000 min/mo"
                    className="px-4 py-2.5 text-right font-mono font-semibold sm:px-6"
                  >
                    ${cfg.monthly_10000_min_usd.toFixed(2)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Framework Parity Boundary */}
      <section className="border-border bg-card rounded-xl border p-5 sm:p-6">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h2 className="flex items-center gap-2 font-mono text-xs font-semibold tracking-wider uppercase">
              <GitCompareArrows className="text-primary size-4" aria-hidden="true" />
              Framework Decoupling Parity ({data.framework_parity.shared_core})
            </h2>
            <p className="text-muted-foreground mt-1.5 text-sm leading-relaxed">
              {data.framework_parity.summary}
            </p>
          </div>
          <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 font-mono text-[11px] text-emerald-300">
            <CheckCircle2 className="size-3.5" aria-hidden="true" />
            Zero Orchestrator Delta Claimed
          </span>
        </div>

        <dl className="mt-4 grid gap-3 font-mono text-xs sm:grid-cols-3">
          <div className="border-border/80 bg-background/50 rounded-lg border px-3.5 py-2.5">
            <dt className="text-muted-foreground text-[10px] uppercase">Primary Runtime</dt>
            <dd className="mt-1 font-semibold">{data.framework_parity.primary_runtime}</dd>
          </div>
          <div className="border-border/80 bg-background/50 rounded-lg border px-3.5 py-2.5">
            <dt className="text-muted-foreground text-[10px] uppercase">Pipecat Parity</dt>
            <dd className="mt-1 font-semibold">{data.framework_parity.parity_runtime}</dd>
          </div>
          <div className="border-border/80 bg-background/50 rounded-lg border px-3.5 py-2.5">
            <dt className="text-muted-foreground text-[10px] uppercase">Local RAG Smoke (n=15)</dt>
            <dd className="mt-1 flex items-center gap-1.5 font-semibold">
              <Cpu className="text-primary size-3.5" aria-hidden="true" />
              {formatMs(data.local_rag_smoke.rag_ms.p50, 2)} p50 ·{' '}
              {formatPct(data.local_rag_smoke.clean_recall_at_5, 0)} Recall@5
            </dd>
          </div>
        </dl>
      </section>
    </main>
  );
}
