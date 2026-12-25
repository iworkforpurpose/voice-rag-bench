import { DollarSign, Gauge, GitCompareArrows, Layers, Zap } from 'lucide-react';
import { type BenchmarkComparisonRow, getBenchmarksData } from '@/lib/dashboard-data';
import { cn } from '@/lib/shadcn/utils';

export const dynamic = 'force-static';

function formatMs(ms: number): string {
  return `${ms.toFixed(1)} ms`;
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

function ComparisonCard({
  id,
  title,
  subtitle,
  rows,
}: {
  id: string;
  title: string;
  subtitle: string;
  rows: BenchmarkComparisonRow[];
}) {
  const bestP50 = Math.min(...rows.map((r) => r.avg_p50_e2e_ms));
  const bestMinCost = Math.min(...rows.map((r) => r.min_cost_per_minute_usd));

  return (
    <article className="border-border bg-card flex flex-col rounded-xl border">
      <div className="border-border/80 border-b px-4 py-3">
        <h3 id={id} className="font-mono text-xs font-semibold tracking-wider uppercase">
          {title}
        </h3>
        <p className="text-muted-foreground mt-0.5 text-xs">{subtitle}</p>
      </div>

      <div tabIndex={0} role="region" aria-labelledby={id} className="table-region flex-1">
        <table className="data-table data-table-stackable text-left text-xs">
          <caption className="sr-only">{title}</caption>
          <thead>
            <tr className="border-border text-muted-foreground border-b font-mono text-[10px] uppercase">
              <th scope="col" className="px-4 py-2.5 font-medium">
                Variant
              </th>
              <th scope="col" className="px-3 py-2.5 text-right font-medium">
                Avg p50 E2E
              </th>
              <th scope="col" className="px-3 py-2.5 text-right font-medium">
                Avg p95 E2E
              </th>
              <th scope="col" className="px-3 py-2.5 text-right font-medium">
                Min $/min
              </th>
              <th scope="col" className="px-4 py-2.5 text-right font-medium">
                Max $/min
              </th>
            </tr>
          </thead>
          <tbody className="divide-border/60 divide-y">
            {rows.map((row) => {
              const isFastest = row.avg_p50_e2e_ms === bestP50;
              const isCheapest = row.min_cost_per_minute_usd === bestMinCost;
              return (
                <tr key={row.key} className="hover:bg-muted/30 transition-colors">
                  <th scope="row" className="px-4 py-2.5 font-medium">
                    <span>{row.label}</span>
                  </th>
                  <td
                    data-label="Avg p50 E2E"
                    className={cn(
                      'px-3 py-2.5 text-right font-mono',
                      isFastest && 'text-primary font-semibold'
                    )}
                  >
                    {formatMs(row.avg_p50_e2e_ms)}
                  </td>
                  <td data-label="Avg p95 E2E" className="px-3 py-2.5 text-right font-mono">
                    {formatMs(row.avg_p95_e2e_ms)}
                  </td>
                  <td
                    data-label="Min $/min"
                    className={cn(
                      'px-3 py-2.5 text-right font-mono',
                      isCheapest && 'font-semibold text-emerald-400'
                    )}
                  >
                    {formatCostPerMin(row.min_cost_per_minute_usd)}
                  </td>
                  <td
                    data-label="Max $/min"
                    className="text-muted-foreground px-4 py-2.5 text-right font-mono"
                  >
                    {formatCostPerMin(row.max_cost_per_minute_usd)}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </article>
  );
}

export default async function BenchmarksPage() {
  const data = await getBenchmarksData();
  const sortedByLatency = [...data.configurations].sort(
    (a, b) => a.latency_p50_ms.e2e_ms - b.latency_p50_ms.e2e_ms
  );
  const sortedByCost = [...data.configurations].sort(
    (a, b) =>
      a.cost_per_minute_usd - b.cost_per_minute_usd ||
      a.latency_p50_ms.e2e_ms - b.latency_p50_ms.e2e_ms
  );
  const fastestVoice = sortedByLatency[0];
  const cheapestVoice = sortedByCost[0];

  const defaultVoiceMonthly10k = cheapestVoice ? cheapestVoice.cost_per_minute_usd * 10_000 : 0;
  const livekitSummary = data.comparisons.by_orchestration.find((r) => r.key === 'livekit');
  const pipecatSummary = data.comparisons.by_orchestration.find((r) => r.key === 'pipecat');
  const orchestrationP50Delta =
    livekitSummary && pipecatSummary
      ? livekitSummary.avg_p50_e2e_ms - pipecatSummary.avg_p50_e2e_ms
      : 0;
  const orchestrationP95Delta =
    livekitSummary && pipecatSummary
      ? livekitSummary.avg_p95_e2e_ms - pipecatSummary.avg_p95_e2e_ms
      : 0;

  const avgRagMs =
    data.queries.length > 0
      ? data.queries.reduce((sum, q) => sum + q.rag_ms, 0) / data.queries.length
      : 0;

  return (
    <main className="mx-auto flex w-full max-w-7xl flex-col gap-6 px-4 py-6 sm:px-6 sm:py-8">
      {/* Header */}
      <header className="border-border bg-card flex flex-wrap items-start justify-between gap-4 rounded-2xl border p-6">
        <div>
          <span className="border-primary/30 bg-primary/10 text-primary inline-flex items-center gap-1.5 rounded-full border px-3 py-1 font-mono text-[11px] font-medium">
            <Layers className="size-3.5" aria-hidden="true" />
            8-Stack Voice Latency &amp; Unit Economics
          </span>
          <h1 className="mt-3 text-2xl font-semibold tracking-tight sm:text-3xl">
            Architecture &amp; Provider Benchmarks
          </h1>
          <p className="text-muted-foreground mt-1.5 max-w-3xl text-sm leading-relaxed">
            Measured local hybrid RAG (
            <code className="font-mono text-xs">{data.rag_embedder}</code>) combined with calibrated
            cloud hop profiles (
            <code className="font-mono text-xs">{data.assumptions.turns_per_minute}</code>{' '}
            turns/min,{' '}
            <code className="font-mono text-xs">{data.assumptions.avg_input_tokens_per_turn}</code>{' '}
            in /{' '}
            <code className="font-mono text-xs">{data.assumptions.avg_output_tokens_per_turn}</code>{' '}
            out tokens,{' '}
            <code className="font-mono text-xs">{data.assumptions.avg_tts_chars_per_turn}</code> TTS
            chars/turn).
          </p>
        </div>

        <div className="border-border bg-background/70 flex flex-col gap-1 rounded-xl border px-3.5 py-2.5 font-mono text-[11px]">
          <span className="text-muted-foreground">
            Mode: <strong className="text-foreground uppercase">{data.mode}</strong>
          </span>
          <span className="text-muted-foreground">
            Configs: <strong className="text-foreground">{data.configurations.length}</strong>
          </span>
          <span className="text-muted-foreground">
            Generated: <strong className="text-foreground">{data.generated_at.slice(0, 10)}</strong>
          </span>
        </div>
      </header>

      {/* KPI Summary Cards */}
      <section
        aria-label="Benchmark key performance indicators"
        className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4"
      >
        <div className="border-border bg-card rounded-xl border p-4">
          <div className="text-muted-foreground flex items-center justify-between font-mono text-[11px] uppercase">
            <span>Fastest Voice p50</span>
            <Zap className="text-primary size-4" aria-hidden="true" />
          </div>
          <p className="mt-2 font-mono text-2xl font-bold">
            {fastestVoice ? formatMs(fastestVoice.latency_p50_ms.e2e_ms) : '—'}
          </p>
          <p className="text-muted-foreground mt-1 text-xs">
            p95 {fastestVoice ? formatMs(fastestVoice.latency_p95_ms.e2e_ms) : '—'} ·{' '}
            {fastestVoice?.asr_label} + {fastestVoice?.tts_label}
          </p>
        </div>

        <div className="border-border bg-card rounded-xl border p-4">
          <div className="text-muted-foreground flex items-center justify-between font-mono text-[11px] uppercase">
            <span>Voice Cost Floor</span>
            <DollarSign className="size-4 text-emerald-400" aria-hidden="true" />
          </div>
          <p className="mt-2 font-mono text-2xl font-bold text-emerald-400">
            {cheapestVoice ? `${formatCostPerMin(cheapestVoice.cost_per_minute_usd)}/min` : '—'}
          </p>
          <p className="text-muted-foreground mt-1 text-xs">
            ${defaultVoiceMonthly10k.toFixed(2)} at 10k min/mo · {cheapestVoice?.asr_label} +{' '}
            {cheapestVoice?.tts_label}
          </p>
        </div>

        <div className="border-border bg-card rounded-xl border p-4">
          <div className="text-muted-foreground flex items-center justify-between font-mono text-[11px] uppercase">
            <span>LiveKit vs. Pipecat</span>
            <GitCompareArrows className="text-primary size-4" aria-hidden="true" />
          </div>
          <p className="mt-2 font-mono text-2xl font-bold">{orchestrationP50Delta.toFixed(1)} ms</p>
          <p className="text-muted-foreground mt-1 text-xs">
            Avg p50 delta ({orchestrationP95Delta.toFixed(1)} ms p95) at identical $0.010/min
            runtime
          </p>
        </div>

        <div className="border-border bg-card rounded-xl border p-4">
          <div className="text-muted-foreground flex items-center justify-between font-mono text-[11px] uppercase">
            <span>Mean Local RAG Hop</span>
            <Gauge className="size-4 text-cyan-400" aria-hidden="true" />
          </div>
          <p className="mt-2 font-mono text-2xl font-bold">{avgRagMs.toFixed(2)} ms</p>
          <p className="text-muted-foreground mt-1 text-xs">
            Across {data.queries.length} measured pack queries ({data.knowledge_pack})
          </p>
        </div>
      </section>

      {/* 3 Voice Dimension Comparison Tables */}
      <section aria-label="Provider dimension comparisons" className="grid gap-4 lg:grid-cols-3">
        <ComparisonCard
          id="cmp-orchestration"
          title="LiveKit Agents vs. Pipecat"
          subtitle="Averaged across all voice ASR and TTS combinations."
          rows={data.comparisons.by_orchestration}
        />
        <ComparisonCard
          id="cmp-asr"
          title="Deepgram Nova-3 Multi vs. Flux Multi"
          subtitle="Multilingual Hindi/Hinglish recognition vs integrated turn-end speed."
          rows={data.comparisons.by_asr}
        />
        <ComparisonCard
          id="cmp-tts"
          title="ElevenLabs Flash v2.5 vs. ElevenLabs v4"
          subtitle="Ultra-low TTFB voice synthesis vs dialogue prosody model."
          rows={data.comparisons.by_tts}
        />
      </section>

      {/* 1,000 vs 10,000 min/month Unit-Cost Breakdown */}
      <section className="border-border bg-card rounded-xl border">
        <div className="border-border/80 border-b px-4 py-3.5 sm:px-6">
          <h2
            id="unit-cost-heading"
            className="font-mono text-xs font-semibold tracking-wider uppercase"
          >
            Monthly Unit-Cost Breakdown (1,000 vs. 10,000 min/month)
          </h2>
          <p className="text-muted-foreground mt-1 text-xs">
            All 8 voice-only stacks sorted by blended $/min (3.0 turns/min, 180s max session).
          </p>
        </div>

        <div
          tabIndex={0}
          role="region"
          aria-labelledby="unit-cost-heading"
          className="table-region"
        >
          <table className="data-table data-table-stackable text-left text-xs">
            <caption className="sr-only">
              Monthly unit-cost breakdown across 8 voice configurations at 1,000 and 10,000 minutes
              per month
            </caption>
            <thead>
              <tr className="border-border text-muted-foreground border-b font-mono text-[10px] uppercase">
                <th scope="col" className="px-4 py-2.5 font-medium sm:px-6">
                  Voice Stack
                </th>
                <th scope="col" className="px-3 py-2.5 text-right font-medium">
                  Blended $/min
                </th>
                <th scope="col" className="px-3 py-2.5 text-right font-medium">
                  1,000 min / mo
                </th>
                <th scope="col" className="px-3 py-2.5 text-right font-medium">
                  10,000 min / mo
                </th>
                <th scope="col" className="px-4 py-2.5 text-right font-medium sm:px-6">
                  vs. Cost Floor
                </th>
              </tr>
            </thead>
            <tbody className="divide-border/60 divide-y">
              {sortedByCost.map((cfg) => {
                const floorCost = cheapestVoice?.cost_per_minute_usd ?? cfg.cost_per_minute_usd;
                const deltaPct =
                  floorCost > 0 ? ((cfg.cost_per_minute_usd - floorCost) / floorCost) * 100 : 0;
                const isFloor = Math.abs(deltaPct) < 0.05;
                return (
                  <tr
                    key={cfg.id}
                    className={cn('hover:bg-muted/30 transition-colors', isFloor && 'bg-primary/5')}
                  >
                    <th scope="row" className="px-4 py-2.5 font-medium sm:px-6">
                      <span className="text-xs font-semibold">
                        {cfg.orchestration_label} · {cfg.asr_label.replace(' Multi', '')} ·{' '}
                        {cfg.tts_label.replace('ElevenLabs ', '')}
                      </span>
                    </th>
                    <td data-label="Blended $/min" className="px-3 py-2.5 text-right font-mono">
                      ${cfg.cost_per_minute_usd.toFixed(6)}
                    </td>
                    <td data-label="1,000 min/mo" className="px-3 py-2.5 text-right font-mono">
                      {formatMonthly(cfg.cost_per_minute_usd, 1000)}
                    </td>
                    <td
                      data-label="10,000 min/mo"
                      className="px-3 py-2.5 text-right font-mono font-semibold"
                    >
                      {formatMonthly(cfg.cost_per_minute_usd, 10000)}
                    </td>
                    <td
                      data-label="vs. Cost Floor"
                      className={cn(
                        'px-4 py-2.5 text-right font-mono sm:px-6',
                        isFloor ? 'font-semibold text-emerald-400' : 'text-muted-foreground'
                      )}
                    >
                      {isFloor ? 'Cost Floor' : `+${deltaPct.toFixed(1)}%`}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Full 8-Configuration Matrix */}
      <section className="border-border bg-card rounded-xl border">
        <div className="border-border/80 border-b px-4 py-3.5 sm:px-6">
          <h2
            id="matrix-8-heading"
            className="font-mono text-xs font-semibold tracking-wider uppercase"
          >
            Full 8-Configuration Latency &amp; Cost Matrix
          </h2>
          <p className="text-muted-foreground mt-1 text-xs">
            Sorted by p50 E2E latency ascending. Scroll horizontally on narrow screens (keyboard
            accessible).
          </p>
        </div>

        <div tabIndex={0} role="region" aria-labelledby="matrix-8-heading" className="table-region">
          <table className="data-table text-left text-xs whitespace-nowrap">
            <caption className="sr-only">
              Full 8-configuration per-hop latency and unit-cost matrix
            </caption>
            <thead>
              <tr className="border-border text-muted-foreground border-b font-mono text-[10px] uppercase">
                <th scope="col" className="px-4 py-2.5 font-medium sm:px-6">
                  Configuration
                </th>
                <th scope="col" className="px-3 py-2.5 text-right font-medium">
                  EOT p50
                </th>
                <th scope="col" className="px-3 py-2.5 text-right font-medium">
                  ASR p50
                </th>
                <th scope="col" className="px-3 py-2.5 text-right font-medium">
                  RAG p50
                </th>
                <th scope="col" className="px-3 py-2.5 text-right font-medium">
                  LLM p50
                </th>
                <th scope="col" className="px-3 py-2.5 text-right font-medium">
                  TTS p50
                </th>
                <th scope="col" className="px-3 py-2.5 text-right font-medium">
                  E2E p50
                </th>
                <th scope="col" className="px-3 py-2.5 text-right font-medium">
                  E2E p95
                </th>
                <th scope="col" className="px-4 py-2.5 text-right font-medium sm:px-6">
                  $/min
                </th>
              </tr>
            </thead>
            <tbody className="divide-border/60 divide-y">
              {sortedByLatency.map((cfg, idx) => (
                <tr key={cfg.id} className="hover:bg-muted/30 transition-colors">
                  <th scope="row" className="px-4 py-2.5 font-medium sm:px-6">
                    <div className="flex items-center gap-2">
                      <span className="text-muted-foreground font-mono text-[10px]">
                        {String(idx + 1).padStart(2, '0')}
                      </span>
                      <span>
                        {cfg.orchestration_label} · {cfg.asr_label.replace(' Multi', '')} ·{' '}
                        {cfg.tts_label.replace('ElevenLabs ', '')}
                      </span>
                    </div>
                  </th>
                  <td className="px-3 py-2.5 text-right font-mono">
                    {cfg.latency_p50_ms.eot_ms.toFixed(1)}
                  </td>
                  <td className="px-3 py-2.5 text-right font-mono">
                    {cfg.latency_p50_ms.asr_ms.toFixed(1)}
                  </td>
                  <td className="px-3 py-2.5 text-right font-mono text-emerald-400">
                    {cfg.latency_p50_ms.rag_ms.toFixed(2)}
                  </td>
                  <td className="px-3 py-2.5 text-right font-mono">
                    {cfg.latency_p50_ms.llm_ttft_ms.toFixed(1)}
                  </td>
                  <td className="px-3 py-2.5 text-right font-mono">
                    {cfg.latency_p50_ms.tts_ttfb_ms.toFixed(1)}
                  </td>
                  <td className="text-primary px-3 py-2.5 text-right font-mono font-semibold">
                    {cfg.latency_p50_ms.e2e_ms.toFixed(1)}
                  </td>
                  <td
                    className={cn(
                      'px-3 py-2.5 text-right font-mono',
                      cfg.latency_p95_ms.e2e_ms > 950 && 'text-amber-300'
                    )}
                  >
                    {cfg.latency_p95_ms.e2e_ms.toFixed(1)}
                  </td>
                  <td className="px-4 py-2.5 text-right font-mono sm:px-6">
                    ${cfg.cost_per_minute_usd.toFixed(4)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </main>
  );
}
