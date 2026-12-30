'use client';

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { TokenSource } from 'livekit-client';
import { AlertTriangle } from 'lucide-react';
import { toast } from 'sonner';
import { useSession } from '@livekit/components-react';
import { AgentSessionProvider } from '@/components/agents-ui/agent-session-provider';
import { ViewController } from '@/components/app/view-controller';
import { WelcomeView } from '@/components/app/welcome-view';
import { CitationsPanel } from '@/components/playground/citations-panel';
import { LatencyWaterfallHud } from '@/components/playground/latency-waterfall-hud';
import { WorkbenchShell } from '@/components/playground/workbench-shell';
import { Toaster } from '@/components/ui/sonner';
import { useAgentErrors } from '@/hooks/useAgentErrors';
import { useDebugMode } from '@/hooks/useDebug';
import type { SamplePrompt } from '@/lib/playground-types';
import { triggerUsageStatsRefresh } from '@/lib/usage-stats-client';

const IN_DEVELOPMENT = process.env.NODE_ENV !== 'production';

function AppSetup() {
  useDebugMode({ enabled: IN_DEVELOPMENT });
  useAgentErrors();

  return null;
}

interface AppProps {
  tokenServerId?: string;
  tokenEndpoint: string;
  agentName?: string;
  isVideoInputSupported: boolean;
}

interface TokenApiResponse {
  serverUrl: string;
  roomName: string;
  participantName: string;
  participantToken: string;
}

interface ActiveVoiceSessionProps extends AppProps {
  selectedPrompt: SamplePrompt | null;
  onSelectPrompt: (prompt: SamplePrompt | null) => void;
  startError: string | null;
  isStarting: boolean;
  sessionAttempt: number;
  onStartFailed: (msg: string) => void;
  onStartSuccess: () => void;
  onSessionEnded: () => void;
  onRetryStart: () => void;
}

/** Mounts LiveKit's useSession only after "Start Voice Call" so idle page loads never burn /api/token quota. */
function ActiveVoiceSession({
  tokenServerId,
  tokenEndpoint,
  agentName,
  selectedPrompt,
  onSelectPrompt,
  startError,
  isStarting,
  sessionAttempt,
  onStartFailed,
  onStartSuccess,
  onSessionEnded,
  onRetryStart,
}: ActiveVoiceSessionProps) {
  const tokenSource = useMemo(() => {
    void sessionAttempt;
    if (tokenServerId) {
      return TokenSource.developmentTokenServer(tokenServerId);
    }
    if (!tokenEndpoint.startsWith('/')) {
      return TokenSource.endpoint(tokenEndpoint);
    }
    let inFlightToken: Promise<TokenApiResponse> | null = null;
    return TokenSource.custom(async (options) => {
      if (inFlightToken) {
        return inFlightToken;
      }
      const resolvedAgent = options.agentName ?? agentName ?? 'voice-rag-agent';
      inFlightToken = (async () => {
        const response = await fetch(tokenEndpoint, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
          },
          body: JSON.stringify({
            room_config: {
              agents: [
                {
                  agent_name: resolvedAgent,
                },
              ],
            },
          }),
        });

        if (!response.ok) {
          let message = `Token endpoint returned HTTP ${response.status}`;
          try {
            const errJson = (await response.json()) as { error?: string };
            if (errJson.error) message = errJson.error;
          } catch {
            const errText = await response.text().catch(() => '');
            if (errText) message = errText;
          }
          throw new Error(message);
        }

        return (await response.json()) as TokenApiResponse;
      })().finally(() => {
        inFlightToken = null;
      });

      return inFlightToken;
    });
  }, [tokenServerId, tokenEndpoint, agentName, sessionAttempt]);

  const session = useSession(tokenSource, {
    agentName: agentName || 'voice-rag-agent',
  });

  const sessionRef = useRef(session);
  sessionRef.current = session;
  const wasConnectedRef = useRef(false);

  useEffect(() => {
    let cancelled = false;
    let startFailed = false;

    sessionRef.current
      .start()
      .then(() => {
        if (!cancelled) {
          onStartSuccess();
        }
      })
      .catch((error: unknown) => {
        startFailed = true;
        if (cancelled) return;
        const msg = error instanceof Error ? error.message : 'Unable to start voice session';
        onStartFailed(msg);
      });

    return () => {
      cancelled = true;
      if (!startFailed) {
        void sessionRef.current.end().catch(() => {});
      }
    };
  }, [onStartFailed, onStartSuccess]);

  useEffect(() => {
    if (session.isConnected) {
      wasConnectedRef.current = true;
    } else if (wasConnectedRef.current) {
      wasConnectedRef.current = false;
      onSessionEnded();
    }
  }, [session.isConnected, onSessionEnded]);

  return (
    <AgentSessionProvider session={session}>
      <AppSetup />
      <main className="w-full">
        <ViewController
          selectedPrompt={selectedPrompt}
          onSelectPrompt={onSelectPrompt}
          startError={startError}
          isStarting={isStarting}
          onStartCall={onRetryStart}
          onSessionEnded={onSessionEnded}
        />
      </main>
    </AgentSessionProvider>
  );
}

export function App({ tokenServerId, tokenEndpoint, agentName, isVideoInputSupported }: AppProps) {
  const [selectedPrompt, setSelectedPrompt] = useState<SamplePrompt | null>(null);
  const [startError, setStartError] = useState<string | null>(null);
  const [isStarting, setIsStarting] = useState(false);
  const [isSessionActive, setIsSessionActive] = useState(false);
  const [sessionAttempt, setSessionAttempt] = useState(0);

  const handleStartCall = useCallback(() => {
    if (isStarting) return;
    setStartError(null);
    setIsStarting(true);
    setSessionAttempt((prev) => prev + 1);
    setIsSessionActive(true);
  }, [isStarting]);

  const handleStartSuccess = useCallback(() => {
    setIsStarting(false);
    triggerUsageStatsRefresh();
    window.setTimeout(triggerUsageStatsRefresh, 1500);
  }, []);

  const handleStartFailed = useCallback((msg: string) => {
    setIsStarting(false);
    setIsSessionActive(false);
    setStartError(msg);
    toast.error('Session failed to start', { description: msg });
  }, []);

  const handleSessionEnded = useCallback(() => {
    setIsStarting(false);
    setIsSessionActive(false);
    setSessionAttempt((prev) => prev + 1);
    triggerUsageStatsRefresh();
    window.setTimeout(triggerUsageStatsRefresh, 1500);
  }, []);

  return (
    <>
      {isSessionActive ? (
        <ActiveVoiceSession
          key={sessionAttempt}
          tokenServerId={tokenServerId}
          tokenEndpoint={tokenEndpoint}
          agentName={agentName}
          isVideoInputSupported={isVideoInputSupported}
          selectedPrompt={selectedPrompt}
          onSelectPrompt={setSelectedPrompt}
          startError={startError}
          isStarting={isStarting}
          sessionAttempt={sessionAttempt}
          onStartFailed={handleStartFailed}
          onStartSuccess={handleStartSuccess}
          onSessionEnded={handleSessionEnded}
          onRetryStart={handleStartCall}
        />
      ) : (
        <main className="w-full">
          <WorkbenchShell
            leftPane={
              <WelcomeView
                selectedPrompt={selectedPrompt}
                onSelectPrompt={setSelectedPrompt}
                startError={startError}
                isStarting={isStarting}
                onStartCall={handleStartCall}
              />
            }
            rightPane={
              <>
                <LatencyWaterfallHud
                  latestTurn={null}
                  turnCount={0}
                  totalCostUsd={0}
                  elapsedSeconds={0}
                />
                <CitationsPanel latestCitations={null} />
              </>
            }
          />
        </main>
      )}
      <Toaster
        icons={{
          warning: <AlertTriangle className="size-4" aria-hidden="true" />,
        }}
        position="top-center"
      />
    </>
  );
}
