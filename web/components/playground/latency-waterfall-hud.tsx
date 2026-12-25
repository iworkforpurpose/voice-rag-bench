'use client';

import { Activity, AlertCircle, DollarSign, Gauge, Radio, Video, Volume2 } from 'lucide-react';
import type {
  AgentStatusPayload,
  TokenAvatarMeta,
  TurnTelemetryPayload,
} from '@/lib/playground-types';
import { cn } from '@/lib/shadcn/utils';

interface LatencyWaterfallHudProps {
  latestTurn: TurnTelemetryPayload | null;
  turnCount: number;
  totalCostUsd: number;
  elapsedSeconds: number;
  agentStatus: AgentStatusPayload | null;
  tokenAvatarMeta: TokenAvatarMeta | null;
  avatarSecondsRemaining: number | null;
}

interface HopSpec {
  key: keyof Pick<
    TurnTelemetryPayload,
    'eot_ms' | 'asr_ms' | 'rag_ms' | 'llm_ttft_ms' | 'tts_ttfb_ms' | 'avatar_sync_ms'
  >;
  label: string;
  colorClass: string;
  dotClass: string;
}

const HOPS: readonly HopSpec[] = [
  { key: 'eot_ms', label: 'EOT', colorClass: 'bg-sky-400', dotClass: 'bg-sky-400' },
  { key: 'asr_ms', label: 'ASR', colorClass: 'bg-cyan-400', dotClass: 'bg-cyan-400' },
  { key: 'rag_ms', label: 'RAG', colorClass: 'bg-emerald-400', dotClass: 'bg-emerald-400' },
  { key: 'llm_ttft_ms', label: 'LLM TTFT', colorClass: 'bg-violet-400', dotClass: 'bg-violet-400' },
  { key: 'tts_ttfb_ms', label: 'TTS TTFB', colorClass: 'bg-amber-400', dotClass: 'bg-amber-400' },
  {
    key: 'avatar_sync_ms',
    label: 'Avatar',
    colorClass: 'bg-rose-400',
    dotClass: 'bg-rose-400',
  },
];

function formatUsd(value: number, decimals: number = 4): string {
  return `$${value.toFixed(decimals)}`;
}

export function LatencyWaterfallHud({
  latestTurn,
  turnCount,
  totalCostUsd,
  elapsedSeconds,
  agentStatus,
  tokenAvatarMeta,
  avatarSecondsRemaining,
}: LatencyWaterfallHudProps) {
  const effectiveMinutes = Math.max(elapsedSeconds / 60, turnCount > 0 ? 1 / 60 : 0);
  const burnRatePerMin = effectiveMinutes > 0 ? totalCostUsd / effectiveMinutes : 0;

  const hopTotal = latestTurn
    ? HOPS.reduce((acc, hop) => acc + Math.max(0, latestTurn[hop.key]), 0)
    : 0;

  const isAvatarActive = agentStatus?.status === 'avatar_active' && agentStatus.avatar_enabled;
  const isFallbackOrStopped =
    agentStatus?.status === 'fallback_voice_only' ||
    agentStatus?.status === 'avatar_stopped' ||
    Boolean(tokenAvatarMeta?.downgraded);

  const statusText = isAvatarActive
    ? `Tavus Avatar Active${avatarSecondsRemaining !== null ? ` · ${avatarSecondsRemaining}s cap left` : ''}`
    : agentStatus?.status === 'avatar_stopped'
      ? '90s Avatar Cap Reached · Voice-Only'
      : agentStatus?.status === 'fallback_voice_only'
        ? 'Tavus Fallback · Voice-Only'
        : tokenAvatarMeta?.downgraded
          ? 'Daily Avatar Cap · Voice-Only'
          : tokenAvatarMeta?.effectiveAvatar
            ? 'Tavus Avatar Requested (90s Cap)'
            : 'Voice-Only Mode';

  const statusReason =
    agentStatus?.reason ?? (tokenAvatarMeta?.downgraded ? tokenAvatarMeta.downgradeReason : null);

  return (
    <section
      aria-labelledby="telemetry-hud-heading"
      className="border-border bg-card rounded-xl border p-4"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Gauge className="text-primary size-4" aria-hidden="true" />
          <h2
            id="telemetry-hud-heading"
            className="font-mono text-xs font-semibold tracking-wider uppercase"
          >
            Latency Waterfall HUD
          </h2>
          <span className="border-border bg-muted text-muted-foreground rounded px-1.5 py-0.5 font-mono text-[10px]">
            rag.telemetry
          </span>
        </div>

        {/* Running Session Cost Badge */}
        <div
          className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1 font-mono text-[11px] font-semibold text-emerald-300"
          title="Running estimated session cost based on rag_core.telemetry.DEFAULT_PRICING"
        >
          <DollarSign className="size-3" aria-hidden="true" />
          <span>{formatUsd(burnRatePerMin, 3)}/min</span>
          <span className="opacity-60">·</span>
          <span>{formatUsd(totalCostUsd, 4)} total</span>
        </div>
      </div>

      {/* Modality / rag.status live banner */}
      <div
        role="status"
        aria-live="polite"
        className={cn(
          'mt-3 flex flex-wrap items-center justify-between gap-2 rounded-lg border px-3 py-2 text-xs',
          isAvatarActive
            ? 'border-cyan-500/30 bg-cyan-500/10 text-cyan-200'
            : isFallbackOrStopped
              ? 'border-amber-500/30 bg-amber-500/10 text-amber-200'
              : 'border-border/80 bg-muted/40 text-muted-foreground'
        )}
      >
        <div className="flex items-center gap-2 font-mono text-[11px] font-medium">
          {isAvatarActive ? (
            <Video className="size-3.5 shrink-0 text-cyan-300" aria-hidden="true" />
          ) : isFallbackOrStopped ? (
            <AlertCircle className="size-3.5 shrink-0 text-amber-300" aria-hidden="true" />
          ) : (
            <Volume2 className="size-3.5 shrink-0" aria-hidden="true" />
          )}
          <span>{statusText}</span>
        </div>
        <span className="font-mono text-[10px] opacity-80">
          Turns: {turnCount} · {Math.floor(elapsedSeconds)}s
        </span>
        {statusReason && (
          <p className="w-full text-[11px] leading-snug opacity-90">{statusReason}</p>
        )}
      </div>

      {/* Waterfall Stacked Bar */}
      {!latestTurn ? (
        <div className="border-border/70 bg-muted/20 text-muted-foreground mt-3 rounded-lg border border-dashed p-4 text-center">
          <div className="flex items-center justify-center gap-1.5 font-mono text-xs">
            <Radio className="size-3.5 opacity-60" aria-hidden="true" />
            <span>Awaiting first completed turn telemetry...</span>
          </div>
          <p className="mt-1 text-[11px]">
            Per-hop latencies (EOT, ASR, RAG, LLM TTFT, TTS TTFB, Avatar Sync) appear here after
            each spoken reply.
          </p>
        </div>
      ) : (
        <div className="mt-3 space-y-3">
          <div className="flex items-baseline justify-between gap-2">
            <span className="text-muted-foreground font-mono text-[11px]">
              Turn <code className="text-foreground">{latestTurn.turn_id}</code>
            </span>
            <div className="flex items-baseline gap-2">
              <span className="text-muted-foreground font-mono text-[10px] uppercase">E2E</span>
              <span className="text-primary font-mono text-base font-bold">
                {latestTurn.e2e_ms.toFixed(1)} ms
              </span>
            </div>
          </div>

          {/* Horizontal Stacked Waterfall Bar */}
          <div
            className="bg-muted flex h-4 w-full overflow-hidden rounded-full border border-white/10"
            role="img"
            aria-label={`Latest turn latency waterfall totaling ${latestTurn.e2e_ms.toFixed(1)} milliseconds`}
          >
            {HOPS.map((hop) => {
              const value = Math.max(0, latestTurn[hop.key]);
              if (value <= 0 || hopTotal <= 0) return null;
              const pct = Math.max(1.5, (value / hopTotal) * 100);
              return (
                <div
                  key={hop.key}
                  style={{ width: `${pct}%` }}
                  title={`${hop.label}: ${value.toFixed(1)} ms`}
                  className={cn(hop.colorClass, 'h-full border-r border-black/30 last:border-r-0')}
                />
              );
            })}
          </div>

          {/* Hop Readout Grid */}
          <div className="grid grid-cols-3 gap-2 sm:grid-cols-6">
            {HOPS.map((hop) => {
              const value = latestTurn[hop.key];
              return (
                <div
                  key={hop.key}
                  className="border-border/70 bg-background/60 rounded-md border px-2 py-1.5"
                >
                  <div className="flex items-center gap-1.5">
                    <span className={cn('size-2 rounded-full', hop.dotClass)} aria-hidden="true" />
                    <span className="text-muted-foreground font-mono text-[10px]">{hop.label}</span>
                  </div>
                  <p className="mt-0.5 font-mono text-xs font-semibold">{value.toFixed(1)} ms</p>
                </div>
              );
            })}
          </div>

          {/* Active Provider Stack */}
          <div className="flex flex-wrap items-center gap-1.5 pt-1">
            <Activity className="text-muted-foreground size-3" aria-hidden="true" />
            {Object.entries(latestTurn.provider_stack).map(([k, v]) => (
              <span
                key={k}
                className="border-border/70 bg-muted/60 text-muted-foreground rounded border px-1.5 py-0.5 font-mono text-[10px]"
              >
                {k}:{v}
              </span>
            ))}
          </div>
        </div>
      )}
    </section>
  );
}
