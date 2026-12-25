'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import { MessageSquareText, Send, Sparkles } from 'lucide-react';
import { toast } from 'sonner';
import {
  useAgent,
  useChat,
  useDataChannel,
  useSessionContext,
  useSessionMessages,
} from '@livekit/components-react';
import { AgentChatTranscript } from '@/components/agents-ui/agent-chat-transcript';
import { AgentControlBar } from '@/components/agents-ui/agent-control-bar';
import { TileLayout } from '@/components/agents-ui/blocks/agent-session-view-01/components/tile-view';
import { CitationsPanel } from '@/components/playground/citations-panel';
import { LatencyWaterfallHud } from '@/components/playground/latency-waterfall-hud';
import {
  type AgentStatusPayload,
  type CitationsPayload,
  SAMPLE_PROMPTS,
  type SamplePrompt,
  type TokenAvatarMeta,
  type TurnTelemetryPayload,
} from '@/lib/playground-types';
import { cn } from '@/lib/shadcn/utils';

interface PlaygroundSessionViewProps {
  themeMode: 'dark' | 'light';
  isVideoInputSupported: boolean;
  tokenAvatarMeta: TokenAvatarMeta | null;
  queuedPrompt: SamplePrompt | null;
  onQueuedPromptConsumed: () => void;
  onSessionEnded: () => void;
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
  themeMode,
  isVideoInputSupported,
  tokenAvatarMeta,
  queuedPrompt,
  onQueuedPromptConsumed,
  onSessionEnded,
  ref,
  className,
  ...props
}: React.ComponentProps<'div'> & PlaygroundSessionViewProps) {
  const session = useSessionContext();
  const { messages } = useSessionMessages(session);
  const agent = useAgent();
  const { send, isSending } = useChat();

  const [isChatOpen, setIsChatOpen] = useState(true);
  const [latestCitations, setLatestCitations] = useState<CitationsPayload | null>(null);
  const [latestTurn, setLatestTurn] = useState<TurnTelemetryPayload | null>(null);
  const [turnCount, setTurnCount] = useState(0);
  const [totalCostUsd, setTotalCostUsd] = useState(0);
  const [agentStatus, setAgentStatus] = useState<AgentStatusPayload | null>(null);
  const [elapsedSeconds, setElapsedSeconds] = useState(0);
  const [avatarSecondsRemaining, setAvatarSecondsRemaining] = useState<number | null>(null);

  const sessionStartRef = useRef<number>(Date.now());
  const sentQueuedRef = useRef<boolean>(false);

  // Elapsed session clock
  useEffect(() => {
    sessionStartRef.current = Date.now();
    const timer = setInterval(() => {
      setElapsedSeconds(Math.floor((Date.now() - sessionStartRef.current) / 1000));
    }, 1000);
    return () => clearInterval(timer);
  }, []);

  // Live 90s Tavus avatar countdown when avatar_active is reported
  useEffect(() => {
    if (agentStatus?.status !== 'avatar_active' || !agentStatus.avatar_enabled) {
      return;
    }
    const maxSec = agentStatus.max_avatar_seconds ?? 90;
    const startedAt = Date.now();
    setAvatarSecondsRemaining(maxSec);

    const timer = setInterval(() => {
      const remaining = Math.max(0, maxSec - Math.floor((Date.now() - startedAt) / 1000));
      setAvatarSecondsRemaining(remaining);
    }, 1000);
    return () => clearInterval(timer);
  }, [agentStatus]);

  // Auto-send queued pre-call prompt once the agent joins
  useEffect(() => {
    if (!queuedPrompt || sentQueuedRef.current || !agent.isConnected) {
      return;
    }
    sentQueuedRef.current = true;
    const timer = setTimeout(() => {
      void send(queuedPrompt.query).finally(() => {
        onQueuedPromptConsumed();
      });
    }, 450);
    return () => clearTimeout(timer);
  }, [queuedPrompt, agent.isConnected, send, onQueuedPromptConsumed]);

  // Listen to rag.citations DataChannel topic
  useDataChannel('rag.citations', (msg) => {
    const parsed = decodeDataPayload<CitationsPayload>(msg.payload);
    if (parsed && Array.isArray(parsed.citations)) {
      setLatestCitations(parsed);
    }
  });

  // Listen to rag.telemetry DataChannel topic
  useDataChannel('rag.telemetry', (msg) => {
    const parsed = decodeDataPayload<TurnTelemetryPayload>(msg.payload);
    if (parsed && typeof parsed.e2e_ms === 'number') {
      setLatestTurn(parsed);
      setTurnCount((prev) => prev + 1);
      setTotalCostUsd((prev) => prev + Math.max(0, parsed.estimated_cost_usd ?? 0));
    }
  });

  // Listen to rag.status DataChannel topic
  useDataChannel('rag.status', (msg) => {
    const parsed = decodeDataPayload<AgentStatusPayload>(msg.payload);
    if (!parsed || !parsed.status) return;
    setAgentStatus(parsed);

    if (parsed.status === 'fallback_voice_only') {
      setAvatarSecondsRemaining(null);
      toast.warning('Tavus Avatar fell back to Voice-Only', {
        description: parsed.reason ?? 'Continuing seamlessly in Voice-Only mode.',
        duration: 8000,
      });
    } else if (parsed.status === 'avatar_stopped') {
      setAvatarSecondsRemaining(0);
      toast.info('90s Tavus Avatar Cap Reached', {
        description: 'Avatar video stopped at 90s; voice conversation continues normally.',
        duration: 8000,
      });
    } else if (parsed.status === 'avatar_active') {
      toast.success('Tavus Avatar Connected', {
        description: `Video active (${parsed.max_avatar_seconds ?? 90}s cap).`,
        duration: 4000,
      });
    }
  });

  const handlePromptSend = useCallback(
    async (query: string) => {
      if (!session.isConnected || isSending) return;
      try {
        await send(query);
      } catch (err) {
        console.error(err);
        toast.error('Failed to send prompt to agent');
      }
    },
    [session.isConnected, isSending, send]
  );

  const handleDisconnect = useCallback(() => {
    void session.end().finally(() => {
      onSessionEnded();
    });
  }, [session, onSessionEnded]);

  return (
    <div
      ref={ref}
      className={cn('mx-auto w-full max-w-7xl px-4 py-4 sm:px-6 sm:py-6', className)}
      {...props}
    >
      <div className="grid gap-4 lg:grid-cols-12">
        {/* Left Stage: Voice/Avatar Visualizer + Transcript + Controls */}
        <section
          aria-label="Live voice and avatar stage"
          className="border-border bg-card @container/agent-session-block relative flex min-h-[540px] flex-col overflow-hidden rounded-xl border lg:col-span-7 lg:h-[calc(100svh-6.5rem)]"
        >
          {/* Top Stage Bar */}
          <div className="border-border/80 bg-card/90 relative z-20 flex flex-wrap items-center justify-between gap-2 border-b px-4 py-2.5">
            <div className="flex items-center gap-2">
              <span
                className={cn(
                  'size-2 rounded-full',
                  agent.isConnected ? 'bg-emerald-400' : 'animate-pulse bg-amber-400'
                )}
                aria-hidden="true"
              />
              <span className="font-mono text-xs font-medium">
                {agent.isConnected
                  ? `Agent ${agent.state ?? 'listening'}`
                  : 'Waiting for agent to join...'}
              </span>
            </div>

            <button
              type="button"
              onClick={() => setIsChatOpen((prev) => !prev)}
              className="border-border bg-background/70 hover:bg-accent text-muted-foreground hover:text-foreground inline-flex cursor-pointer items-center gap-1.5 rounded-md border px-2.5 py-1 font-mono text-[11px]"
            >
              <MessageSquareText className="size-3.5" aria-hidden="true" />
              <span>{isChatOpen ? 'Hide Transcript' : 'Show Transcript'}</span>
            </button>
          </div>

          {/* Main Visualizer / Video + Transcript Area */}
          <div className="relative min-h-[300px] flex-1 overflow-hidden">
            {isChatOpen && (
              <div className="absolute inset-x-0 top-24 bottom-0 z-10 overflow-hidden sm:top-28">
                <AgentChatTranscript
                  agentState={agent.state}
                  messages={messages}
                  className="mx-auto h-full max-w-2xl **:data-[slot=message-scroller-content]:p-4"
                />
              </div>
            )}

            <TileLayout
              isChatOpen={isChatOpen}
              themeMode={themeMode}
              audioVisualizer={{ type: 'bar' }}
            />
          </div>

          {/* Live Quick Prompt Chips + Control Bar */}
          <div className="border-border/80 bg-card/95 relative z-20 border-t p-3 sm:p-4">
            <div className="mb-2.5 flex flex-wrap items-center gap-1.5">
              <span className="text-muted-foreground inline-flex items-center gap-1 font-mono text-[10px] uppercase">
                <Sparkles className="text-primary size-3" aria-hidden="true" />
                Ask now:
              </span>
              {SAMPLE_PROMPTS.map((prompt) => (
                <button
                  key={prompt.id}
                  type="button"
                  disabled={!agent.isConnected || isSending}
                  onClick={() => void handlePromptSend(prompt.query)}
                  className="border-border bg-background/70 hover:border-primary/50 hover:bg-primary/10 inline-flex cursor-pointer items-center gap-1 rounded-full border px-2.5 py-1 font-mono text-[11px] transition-colors disabled:cursor-not-allowed disabled:opacity-50"
                  title={prompt.query}
                >
                  <span>{prompt.label}</span>
                  <Send className="size-2.5 opacity-70" aria-hidden="true" />
                </button>
              ))}
            </div>

            <AgentControlBar
              variant="livekit"
              controls={{
                leave: true,
                microphone: true,
                chat: true,
                camera: isVideoInputSupported,
                screenShare: isVideoInputSupported,
              }}
              isChatOpen={isChatOpen}
              isConnected={session.isConnected}
              onDisconnect={handleDisconnect}
              onIsChatOpenChange={setIsChatOpen}
            />
          </div>
        </section>

        {/* Right Telemetry & Citations Sidebar */}
        <aside
          aria-label="Live RAG telemetry and citations"
          className="flex flex-col gap-4 lg:col-span-5 lg:h-[calc(100svh-6.5rem)]"
        >
          <LatencyWaterfallHud
            latestTurn={latestTurn}
            turnCount={turnCount}
            totalCostUsd={totalCostUsd}
            elapsedSeconds={elapsedSeconds}
            agentStatus={agentStatus}
            tokenAvatarMeta={tokenAvatarMeta}
            avatarSecondsRemaining={avatarSecondsRemaining}
          />
          <div className="min-h-0 flex-1 overflow-hidden *:h-full">
            <CitationsPanel latestCitations={latestCitations} />
          </div>
        </aside>
      </div>
    </div>
  );
}
