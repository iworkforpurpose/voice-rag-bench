'use client';

import { Zap } from 'lucide-react';
import type { TurnTelemetryPayload } from '@/lib/playground-types';
import { cn } from '@/lib/shadcn/utils';

interface LatencyWaterfallHudProps {
  latestTurn: TurnTelemetryPayload | null;
  turnCount: number;
  totalCostUsd: number;
  elapsedSeconds: number;
}

interface HopSpec {
  key: keyof Pick<
    TurnTelemetryPayload,
    'eot_ms' | 'asr_ms' | 'rag_ms' | 'llm_ttft_ms' | 'tts_ttfb_ms'
  >;
  label: string;
  toneVar: string;
}

const HOPS: readonly HopSpec[] = [
  { key: 'eot_ms', label: 'EOT', toneVar: 'var(--hop-1)' },
  { key: 'asr_ms', label: 'ASR', toneVar: 'var(--hop-2)' },
  { key: 'rag_ms', label: 'RAG', toneVar: 'var(--hop-3)' },
  { key: 'llm_ttft_ms', label: 'LLM TTFT', toneVar: 'var(--hop-4)' },
  { key: 'tts_ttfb_ms', label: 'TTS TTFB', toneVar: 'var(--hop-5)' },
];

function formatUsd(value: number, decimals = 4): string {
  return `$${value.toFixed(decimals)}`;
}

export function LatencyWaterfallHud({
  latestTurn,
  turnCount,
  totalCostUsd,
  elapsedSeconds,
}: LatencyWaterfallHudProps) {
  const effectiveMinutes = Math.max(elapsedSeconds / 60, turnCount > 0 ? 1 / 60 : 0);
  const burnRatePerMin = effectiveMinutes > 0 ? totalCostUsd / effectiveMinutes : 0;

  const hopTotal = latestTurn
    ? HOPS.reduce((acc, hop) => acc + Math.max(0, latestTurn[hop.key]), 0)
    : 0;

  let slowestHopKey: HopSpec['key'] | null = null;
  if (latestTurn) {
    let maxMs = 0;
    for (const hop of HOPS) {
      const value = Math.max(0, latestTurn[hop.key]);
      if (value > maxMs) {
        maxMs = value;
        slowestHopKey = hop.key;
      }
    }
  }

  return (
    <section
      aria-labelledby="telemetry-hud-heading"
      className="rounded-sm border border-[var(--hairline)] bg-[var(--surface)]"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--hairline)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2">
          <h2
            id="telemetry-hud-heading"
            className="font-mono text-xs font-semibold tracking-wide text-[var(--ink)] uppercase"
          >
            Latency Waterfall
          </h2>
          <span className="font-mono text-xs text-[var(--ink-muted)]">rag.telemetry</span>
        </div>

        <div className="flex flex-wrap items-center gap-3 font-mono text-xs tabular-nums">
          <span className="text-[var(--ink-secondary)]">
            Turns: {turnCount} · {Math.floor(elapsedSeconds)}s
          </span>
          <span
            className="font-semibold text-[var(--ink)]"
            title="Running estimated session cost based on rag_core.telemetry.DEFAULT_PRICING"
          >
            {formatUsd(burnRatePerMin, 3)}/min · {formatUsd(totalCostUsd, 4)}
          </span>
        </div>
      </div>

      {!latestTurn ? (
        <div>
          <div className="px-4 py-4 sm:px-5">
            <div className="flex items-baseline justify-between gap-2">
              <span className="font-mono text-xs text-[var(--ink-muted)]">Idle baseline</span>
              <span className="font-mono text-2xl font-semibold text-[var(--ink-muted)] tabular-nums">
                0.0 ms
              </span>
            </div>
            <p className="mt-2 text-xs leading-relaxed text-[var(--ink-secondary)]">
              Per-hop turn latencies (EOT, ASR, RAG, LLM TTFT, TTS TTFB) and session cost stream
              here after each spoken or text turn.
            </p>
          </div>
          <div className="grid grid-cols-2 divide-y divide-[var(--hairline)] border-t border-[var(--hairline)] sm:grid-cols-5 sm:divide-x sm:divide-y-0">
            {HOPS.map((hop) => (
              <div key={hop.key} className="px-3 py-2.5">
                <p className="font-mono text-xs text-[var(--ink-muted)]">{hop.label}</p>
                <p className="mt-1 font-mono text-sm text-[var(--ink-secondary)] tabular-nums">
                  -- ms
                </p>
              </div>
            ))}
          </div>
        </div>
      ) : (
        <div>
          <div className="px-4 py-4 sm:px-5">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-mono text-xs text-[var(--ink-secondary)]">
                  Turn <code className="text-[var(--ink)]">{latestTurn.turn_id}</code>
                </span>
                {latestTurn.cache_hit === true && (
                  <span
                    data-testid="cache-hit-badge"
                    className="inline-flex items-center gap-1 rounded-sm border border-[var(--status-ok)] bg-[var(--status-ok-bg)] px-2 py-0.5 font-mono text-xs font-semibold text-[var(--status-ok)]"
                    title="Served pre-encoded Opus audio from SemanticAudioCache with $0 LLM and $0 TTS cost"
                  >
                    <Zap className="size-3" aria-hidden="true" />
                    <span>Cache Hit ($0 LLM/TTS)</span>
                  </span>
                )}
              </div>

              <div className="flex items-baseline gap-2">
                <span className="font-mono text-xs text-[var(--ink-muted)] uppercase">E2E</span>
                <span className="font-mono text-2xl font-semibold text-[var(--accent)] tabular-nums">
                  {latestTurn.e2e_ms.toFixed(1)} ms
                </span>
              </div>
            </div>

            <div
              className="mt-3 flex h-3 w-full overflow-hidden rounded-sm border border-[var(--hairline)] bg-[var(--surface-inset)]"
              role="img"
              aria-label={`Latest turn latency waterfall totaling ${latestTurn.e2e_ms.toFixed(1)} milliseconds`}
            >
              {HOPS.map((hop) => {
                const value = Math.max(0, latestTurn[hop.key]);
                if (value <= 0 || hopTotal <= 0) return null;
                const pct = Math.max(2, (value / hopTotal) * 100);
                const isSlowest = hop.key === slowestHopKey;
                return (
                  <div
                    key={hop.key}
                    style={{
                      width: `${pct}%`,
                      backgroundColor: isSlowest ? 'var(--accent)' : hop.toneVar,
                    }}
                    title={`${hop.label}: ${value.toFixed(1)} ms${isSlowest ? ' (slowest hop)' : ''}`}
                    className="h-full border-r border-[var(--surface)] last:border-r-0"
                  />
                );
              })}
            </div>
          </div>

          <div className="grid grid-cols-2 divide-y divide-[var(--hairline)] border-t border-[var(--hairline)] sm:grid-cols-5 sm:divide-x sm:divide-y-0">
            {HOPS.map((hop) => {
              const value = latestTurn[hop.key];
              const isSlowest = hop.key === slowestHopKey && value > 0;
              return (
                <div
                  key={hop.key}
                  className={cn('px-3 py-2.5', isSlowest && 'bg-[var(--accent-subtle)]')}
                >
                  <div className="flex items-center gap-1.5">
                    <span
                      className="size-2 shrink-0 rounded-[1px]"
                      style={{ backgroundColor: isSlowest ? 'var(--accent)' : hop.toneVar }}
                      aria-hidden="true"
                    />
                    <span className="font-mono text-xs text-[var(--ink-muted)]">{hop.label}</span>
                  </div>
                  <p
                    className={cn(
                      'mt-1 font-mono text-sm tabular-nums',
                      isSlowest ? 'font-semibold text-[var(--accent)]' : 'text-[var(--ink)]'
                    )}
                  >
                    {value.toFixed(1)} ms
                  </p>
                </div>
              );
            })}
          </div>

          <div className="flex flex-wrap items-center gap-x-3 gap-y-1 border-t border-[var(--hairline)] bg-[var(--surface-inset)] px-4 py-2 font-mono text-xs text-[var(--ink-secondary)] sm:px-5">
            {Object.entries(latestTurn.provider_stack).map(([k, v]) => (
              <span key={k}>
                {k}:{v}
              </span>
            ))}
          </div>
        </div>
      )}
    </section>
  );
}
