'use client';

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { TokenSource } from 'livekit-client';
import { toast } from 'sonner';
import { useSession } from '@livekit/components-react';
import { WarningIcon } from '@phosphor-icons/react/dist/ssr';
import { AgentSessionProvider } from '@/components/agents-ui/agent-session-provider';
import { StartAudioButton } from '@/components/agents-ui/start-audio-button';
import { ViewController } from '@/components/app/view-controller';
import { Toaster } from '@/components/ui/sonner';
import { useAgentErrors } from '@/hooks/useAgentErrors';
import { useDebugMode } from '@/hooks/useDebug';
import type { SamplePrompt } from '@/lib/playground-types';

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

export function App({ tokenServerId, tokenEndpoint, agentName, isVideoInputSupported }: AppProps) {
  const [selectedPrompt, setSelectedPrompt] = useState<SamplePrompt | null>(null);
  const [startError, setStartError] = useState<string | null>(null);
  const [isStarting, setIsStarting] = useState(false);
  const [sessionAttempt, setSessionAttempt] = useState(0);

  const tokenSource = useMemo(() => {
    void sessionAttempt;
    if (tokenServerId) {
      return TokenSource.developmentTokenServer(tokenServerId);
    }
    if (!tokenEndpoint.startsWith('/')) {
      return TokenSource.endpoint(tokenEndpoint);
    }
    return TokenSource.custom(async (options) => {
      const resolvedAgent = options.agentName ?? agentName ?? 'voice-rag-agent';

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
    });
  }, [tokenServerId, tokenEndpoint, agentName, sessionAttempt]);

  const session = useSession(tokenSource, {
    agentName: agentName || 'voice-rag-agent',
  });

  const handleStartCall = useCallback(async () => {
    setStartError(null);
    setIsStarting(true);
    try {
      await session.start();
    } catch (error) {
      const msg = error instanceof Error ? error.message : 'Unable to start voice session';
      setStartError(msg);
      toast.error('Session failed to start', { description: msg });
    } finally {
      setIsStarting(false);
    }
  }, [session]);

  const wasConnectedRef = useRef(false);
  useEffect(() => {
    if (session.isConnected) {
      wasConnectedRef.current = true;
    } else if (wasConnectedRef.current) {
      wasConnectedRef.current = false;
      setSessionAttempt((prev) => prev + 1);
    }
  }, [session.isConnected]);

  return (
    <AgentSessionProvider session={session}>
      <AppSetup />
      <main className="flex min-h-[calc(100svh-3.5rem)] w-full flex-col justify-center">
        <ViewController
          isVideoInputSupported={isVideoInputSupported}
          selectedPrompt={selectedPrompt}
          onSelectPrompt={setSelectedPrompt}
          startError={startError}
          isStarting={isStarting}
          onStartCall={() => void handleStartCall()}
          onSessionEnded={() => setSessionAttempt((prev) => prev + 1)}
        />
      </main>
      <StartAudioButton label="Start Audio" />
      <Toaster
        icons={{
          warning: <WarningIcon weight="bold" />,
        }}
        position="top-center"
        className="toaster group"
        style={
          {
            '--normal-bg': 'var(--popover)',
            '--normal-text': 'var(--popover-foreground)',
            '--normal-border': 'var(--border)',
          } as React.CSSProperties
        }
      />
    </AgentSessionProvider>
  );
}
