'use client';

import { useEffect, useRef, useState } from 'react';
import { useDataChannel } from '@livekit/components-react';
import { CitationsPanel } from '@/components/playground/citations-panel';
import { LatencyWaterfallHud } from '@/components/playground/latency-waterfall-hud';
import { VoiceStage } from '@/components/playground/voice-stage';
import { WorkbenchShell } from '@/components/playground/workbench-shell';
import type { CitationsPayload, SamplePrompt, TurnTelemetryPayload } from '@/lib/playground-types';
import { triggerUsageStatsRefresh } from '@/lib/usage-stats-client';

interface PlaygroundSessionViewProps {
  queuedPrompt: SamplePrompt | null;
  onQueuedPromptConsumed: () => void;
  onSessionEnded: () => void;
  isConnected: boolean;
  selectedPrompt: SamplePrompt | null;
  onSelectPrompt: (prompt: SamplePrompt | null) => void;
  startError: string | null;
  isStarting: boolean;
  onStartCall: () => void;
  welcomeView: React.ReactNode;
}

function decodeDataPayload<T>(payload: Uint8Array): T | null {
  try {
    const text = new TextDecoder().decode(payload);
    return JSON.parse(text) as T;
  } catch {
    return null;
  }
}

export function PlaygroundSessionView({
  queuedPrompt,
  onQueuedPromptConsumed,
  onSessionEnded,
  isConnected,
  welcomeView,
}: PlaygroundSessionViewProps) {
  const [latestCitations, setLatestCitations] = useState<CitationsPayload | null>(null);
  const [latestTurn, setLatestTurn] = useState<TurnTelemetryPayload | null>(null);
  const [turnCount, setTurnCount] = useState(0);
  const [totalCostUsd, setTotalCostUsd] = useState(0);
  const [elapsedSeconds, setElapsedSeconds] = useState(0);

  const sessionStartRef = useRef<number>(Date.now());

  useEffect(() => {
    if (!isConnected) return;
    sessionStartRef.current = Date.now();
    const timer = setInterval(() => {
      setElapsedSeconds(Math.floor((Date.now() - sessionStartRef.current) / 1000));
    }, 1000);
    return () => clearInterval(timer);
  }, [isConnected]);

  useDataChannel('rag.citations', (msg) => {
    const parsed = decodeDataPayload<CitationsPayload>(msg.payload);
    if (parsed && Array.isArray(parsed.citations)) {
      setLatestCitations(parsed);
    }
  });

  useDataChannel('rag.telemetry', (msg) => {
    const parsed = decodeDataPayload<TurnTelemetryPayload>(msg.payload);
    if (parsed && typeof parsed.e2e_ms === 'number') {
      setLatestTurn(parsed);
      setTurnCount((prev) => {
        if (prev === 0) {
          window.setTimeout(triggerUsageStatsRefresh, 800);
        }
        return prev + 1;
      });
      setTotalCostUsd((prev) => prev + Math.max(0, parsed.estimated_cost_usd ?? 0));
    }
  });

  const inspectorCount = (latestCitations?.citations.length ?? 0) + (turnCount > 0 ? 1 : 0);

  return (
    <WorkbenchShell
      inspectorCount={inspectorCount}
      leftPane={
        isConnected ? (
          <VoiceStage
            queuedPrompt={queuedPrompt}
            onQueuedPromptConsumed={onQueuedPromptConsumed}
            onSessionEnded={onSessionEnded}
            elapsedSeconds={elapsedSeconds}
          />
        ) : (
          welcomeView
        )
      }
      rightPane={
        <>
          <LatencyWaterfallHud
            latestTurn={latestTurn}
            turnCount={turnCount}
            totalCostUsd={totalCostUsd}
            elapsedSeconds={elapsedSeconds}
          />
          <CitationsPanel latestCitations={latestCitations} />
        </>
      }
    />
  );
}
