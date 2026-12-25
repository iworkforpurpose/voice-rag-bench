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
import type { SamplePrompt, TokenAvatarMeta } from '@/lib/playground-types';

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
  avatar_enabled?: boolean;
  avatar_downgraded?: boolean;
  avatar_downgrade_reason?: string | null;
  avatar_cap_remaining?: number;
}

export function App({ tokenServerId, tokenEndpoint, agentName, isVideoInputSupported }: AppProps) {
  const [avatarEnabled, setAvatarEnabled] = useState(false);
  const [selectedPrompt, setSelectedPrompt] = useState<SamplePrompt | null>(null);
  const [tokenAvatarMeta, setTokenAvatarMeta] = useState<TokenAvatarMeta | null>(null);
  const [startError, setStartError] = useState<string | null>(null);
  const [isStarting, setIsStarting] = useState(false);
  const [sessionAttempt, setSessionAttempt] = useState(0);

  const requestedAvatarRef = useRef(avatarEnabled);
  requestedAvatarRef.current = avatarEnabled;

  const tokenSource = useMemo(() => {
    void sessionAttempt;
    if (tokenServerId) {
      return TokenSource.developmentTokenServer(tokenServerId);
    }
    if (!tokenEndpoint.startsWith('/')) {
      return TokenSource.endpoint(tokenEndpoint);
    }
    return TokenSource.custom(async (options) => {
      let requestedAvatar = requestedAvatarRef.current;
      if (options.agentMetadata) {
        try {
          const parsed = JSON.parse(options.agentMetadata) as { avatar_enabled?: boolean };
          if (typeof parsed.avatar_enabled === 'boolean') {
            requestedAvatar = parsed.avatar_enabled;
          }
        } catch {
          // Use latest toggle state if metadata isn't JSON.
        }
      }

      const resolvedAgent = options.agentName ?? agentName ?? 'voice-rag-agent';
      const dispatchMetadata = JSON.stringify({ avatar_enabled: requestedAvatar });

      const response = await fetch(tokenEndpoint, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          avatar_enabled: requestedAvatar,
          room_config: {
            metadata: dispatchMetadata,
            agents: [
              {
                agent_name: resolvedAgent,
                metadata: dispatchMetadata,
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

      const data = (await response.json()) as TokenApiResponse;
      const effectiveAvatar = Boolean(data.avatar_enabled);
      const downgraded = Boolean(data.avatar_downgraded);
      const downgradeReason = data.avatar_downgrade_reason ?? null;

      setTokenAvatarMeta({
        requestedAvatar,
        effectiveAvatar,
        downgraded,
        downgradeReason,
        capRemaining:
          typeof data.avatar_cap_remaining === 'number' ? data.avatar_cap_remaining : null,
      });

      if (downgraded && downgradeReason) {
        toast.warning('Daily Tavus Avatar Cap Reached', {
          description: downgradeReason,
          duration: 8000,
        });
      }

      return data;
    });
  }, [tokenServerId, tokenEndpoint, agentName, sessionAttempt]);

  const agentMetadata = useMemo(
    () => JSON.stringify({ avatar_enabled: avatarEnabled }),
    [avatarEnabled]
  );

  const session = useSession(tokenSource, {
    agentName: agentName || 'voice-rag-agent',
    agentMetadata,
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
          avatarEnabled={avatarEnabled}
          onAvatarEnabledChange={setAvatarEnabled}
          selectedPrompt={selectedPrompt}
          onSelectPrompt={setSelectedPrompt}
          tokenAvatarMeta={tokenAvatarMeta}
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
