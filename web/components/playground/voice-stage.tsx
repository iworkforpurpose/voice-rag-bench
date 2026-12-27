'use client';

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Track } from 'livekit-client';
import { Mic, MicOff, PhoneOff, Send, SlidersHorizontal } from 'lucide-react';
import { toast } from 'sonner';
import {
  type ReceivedMessage,
  useAgent,
  useChat,
  useMaybeRoomContext,
  useMediaDeviceSelect,
  useSessionContext,
  useSessionMessages,
} from '@livekit/components-react';
import { StartAudioButton } from '@/components/agents-ui/start-audio-button';
import { VoiceLevelMeter } from '@/components/playground/voice-level-meter';
import { Button } from '@/components/ui/button';
import { useInputControls, usePublishPermissions } from '@/hooks/agents-ui/use-agent-control-bar';
import {
  createQueuedPromptCoordinator,
  resolveChatInputState,
} from '@/lib/playground-session-helpers';
import { SAMPLE_PROMPTS, type SamplePrompt } from '@/lib/playground-types';
import { cn } from '@/lib/shadcn/utils';

interface VoiceStageProps {
  queuedPrompt: SamplePrompt | null;
  onQueuedPromptConsumed: () => void;
  onSessionEnded: () => void;
  elapsedSeconds: number;
}

function formatClock(seconds: number): string {
  const mins = Math.floor(seconds / 60);
  const secs = Math.floor(seconds % 60);
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}

function formatMessageTime(timestamp: number): string {
  return new Date(timestamp).toLocaleTimeString('en-US', {
    hour12: false,
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  });
}

export function VoiceStage({
  queuedPrompt,
  onQueuedPromptConsumed,
  onSessionEnded,
  elapsedSeconds,
}: VoiceStageProps) {
  const session = useSessionContext();
  const { messages } = useSessionMessages(session);
  const agent = useAgent();
  const { send, isSending } = useChat();
  const room = useMaybeRoomContext();
  const publishPermissions = usePublishPermissions();

  const [isComposerOpen, setIsComposerOpen] = useState(true);
  const [messageText, setMessageText] = useState('');
  const [sendError, setSendError] = useState<string | null>(null);
  const [isDisconnecting, setIsDisconnecting] = useState(false);

  const transcriptEndRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const sendRef = useRef(send);
  sendRef.current = send;
  const onQueuedPromptConsumedRef = useRef(onQueuedPromptConsumed);
  onQueuedPromptConsumedRef.current = onQueuedPromptConsumed;
  const queuedCoordinator = useMemo(() => createQueuedPromptCoordinator(450), []);

  const { microphoneToggle, handleAudioDeviceChange, handleMicrophoneDeviceSelectError } =
    useInputControls({
      saveUserChoices: true,
      onDeviceError: ({ error }) => {
        toast.error('Microphone error', { description: error.message });
      },
    });

  const { devices, activeDeviceId, setActiveMediaDevice } = useMediaDeviceSelect({
    room,
    kind: 'audioinput',
    requestPermissions: microphoneToggle.enabled,
    onError: handleMicrophoneDeviceSelectError,
  });

  const audioDevices = useMemo(() => devices.filter((d) => d.deviceId !== ''), [devices]);

  useEffect(() => {
    return queuedCoordinator.schedule(
      queuedPrompt,
      agent.isConnected,
      (query) => sendRef.current(query),
      () => onQueuedPromptConsumedRef.current(),
      (err) => {
        console.error(err);
        toast.error('Failed to send queued prompt to agent');
      }
    );
  }, [queuedPrompt, agent.isConnected, queuedCoordinator]);

  useEffect(() => {
    transcriptEndRef.current?.scrollIntoView({ block: 'nearest' });
  }, [messages.length, agent.state]);

  const inputState = resolveChatInputState({
    isChatOpen: isComposerOpen,
    isAgentConnected: agent.isConnected,
    isSending,
  });

  const sendMessage = useCallback(
    async (query: string) => {
      if (!session.isConnected || !agent.isConnected || isSending) return;
      const trimmed = query.trim();
      if (!trimmed) return;
      try {
        setSendError(null);
        await send(trimmed);
      } catch (err) {
        const msg = err instanceof Error ? err.message : 'Failed to send message';
        setSendError(msg);
        toast.error('Failed to send message to agent', { description: msg });
      }
    },
    [session.isConnected, agent.isConnected, isSending, send]
  );

  const handleComposerSubmit = async (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (inputState.disabled || messageText.trim().length === 0) return;
    const text = messageText;
    setMessageText('');
    await sendMessage(text);
  };

  const handleKeyDown = async (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.nativeEvent.isComposing) return;
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      if (inputState.disabled || messageText.trim().length === 0) return;
      const text = messageText;
      setMessageText('');
      await sendMessage(text);
    }
  };

  const handleDisconnect = useCallback(() => {
    if (isDisconnecting) return;
    setIsDisconnecting(true);
    void session.end().finally(() => {
      onSessionEnded();
    });
  }, [isDisconnecting, session, onSessionEnded]);

  const workerStatusText = agent.isConnected
    ? `Agent ${agent.state ?? 'listening'}`
    : 'Connecting to ap-south voice worker (first call may take ~5 to 10s to wake)...';

  return (
    <section
      aria-label="Live voice console"
      className="flex flex-col rounded-sm border border-[var(--hairline)] bg-[var(--surface)]"
    >
      {/* Meter & Status Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--hairline)] px-4 py-3 sm:px-6">
        <div className="flex min-w-0 items-center gap-2.5">
          <span
            className={cn(
              'size-2 shrink-0 rounded-full',
              agent.isConnected
                ? 'bg-[var(--status-ok)]'
                : 'ui-pulse-reduced animate-pulse bg-[var(--accent)]'
            )}
            aria-hidden="true"
          />
          <span className="truncate font-mono text-xs font-semibold text-[var(--ink)]">
            {workerStatusText}
          </span>
          <span className="sr-only" role="status" aria-live="polite">
            {agent.isConnected ? 'Voice worker connected' : workerStatusText}
          </span>
        </div>

        <div className="flex items-center gap-3">
          <VoiceLevelMeter />
          <span className="font-mono text-xs text-[var(--ink-muted)] tabular-nums">
            {formatClock(elapsedSeconds)}
          </span>
          <StartAudioButton label="Allow audio" size="sm" variant="outline" />
        </div>
      </div>

      {/* Chronological Engineering Transcript */}
      <div className="max-h-[460px] min-h-[300px] overflow-y-auto px-4 py-4 sm:px-6">
        {messages.length === 0 ? (
          <div className="flex min-h-[240px] flex-col justify-center">
            <p className="font-mono text-xs font-semibold text-[var(--ink)]">
              Session connected. Ready for voice or text turn.
            </p>
            <p className="mt-1 text-xs leading-relaxed text-[var(--ink-secondary)]">
              Speak into your microphone or pick a bilingual prompt below once the worker status
              reads connected.
            </p>
          </div>
        ) : (
          <ol className="divide-y divide-[var(--hairline)]" aria-label="Conversation transcript">
            {messages.map((msg: ReceivedMessage) => {
              const isUser = Boolean(msg.from?.isLocal);
              return (
                <li key={msg.id} className="py-3 first:pt-0 last:pb-0">
                  <div className="flex items-center gap-2 font-mono text-xs">
                    <span
                      className={cn(
                        'font-semibold',
                        isUser ? 'text-[var(--ink)]' : 'text-[var(--accent)]'
                      )}
                    >
                      {isUser ? 'YOU' : 'AGENT'}
                    </span>
                    <span className="text-[var(--ink-muted)] tabular-nums">
                      {formatMessageTime(msg.timestamp)}
                    </span>
                  </div>
                  <p className="mt-1 text-sm leading-relaxed whitespace-pre-wrap text-[var(--ink)]">
                    {msg.message}
                  </p>
                </li>
              );
            })}
            {agent.state === 'thinking' && (
              <li className="py-3" role="status">
                <p className="font-mono text-xs text-[var(--ink-muted)]">Agent thinking...</p>
              </li>
            )}
          </ol>
        )}
        <div ref={transcriptEndRef} />
      </div>

      {/* Quick Prompts + Composer + Audio Hardware Bar */}
      <div className="border-t border-[var(--hairline)] bg-[var(--surface-inset)] px-4 py-4 sm:px-6">
        <div className="flex flex-wrap items-center gap-2">
          <span className="font-mono text-xs text-[var(--ink-muted)]">Ask now:</span>
          {SAMPLE_PROMPTS.map((prompt) => (
            <Button
              key={prompt.id}
              type="button"
              variant="outline"
              size="sm"
              disabled={!agent.isConnected || isSending}
              onClick={() => void sendMessage(prompt.query)}
              title={prompt.query}
            >
              <span>{prompt.label}</span>
            </Button>
          ))}
        </div>

        {isComposerOpen && (
          <form onSubmit={(e) => void handleComposerSubmit(e)} className="mt-3">
            <label
              htmlFor="live-agent-input"
              className="block font-mono text-xs font-semibold text-[var(--ink-secondary)]"
            >
              Message agent
            </label>
            <div className="mt-1.5 flex items-end gap-2">
              <textarea
                ref={inputRef}
                id="live-agent-input"
                rows={2}
                value={messageText}
                disabled={inputState.disabled}
                placeholder={inputState.placeholder}
                onKeyDown={(e) => void handleKeyDown(e)}
                onChange={(e) => {
                  if (sendError) setSendError(null);
                  setMessageText(e.target.value);
                }}
                className="min-h-11 flex-1 resize-y rounded-sm border border-[var(--control-border)] bg-[var(--surface)] px-3 py-2 text-base text-[var(--ink)] placeholder:text-[var(--ink-muted)] disabled:cursor-not-allowed disabled:opacity-50 sm:text-sm"
              />
              <Button
                type="submit"
                variant="outline"
                disabled={inputState.disabled || messageText.trim().length === 0}
                isPending={isSending}
                aria-label={isSending ? 'Sending message' : 'Send message'}
              >
                <Send className="size-4" aria-hidden="true" />
                <span>Send</span>
              </Button>
            </div>
            {sendError && (
              <p role="alert" className="mt-2 font-mono text-xs text-[var(--status-fail)]">
                {sendError}
              </p>
            )}
          </form>
        )}

        <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-[var(--hairline)] pt-3">
          <div className="flex flex-wrap items-center gap-2">
            {publishPermissions.microphone && (
              <Button
                type="button"
                variant="outline"
                aria-pressed={microphoneToggle.enabled}
                disabled={microphoneToggle.pending}
                onClick={() => void microphoneToggle.toggle()}
              >
                {microphoneToggle.enabled ? (
                  <Mic className="size-4" aria-hidden="true" />
                ) : (
                  <MicOff className="size-4 text-[var(--status-fail)]" aria-hidden="true" />
                )}
                <span>{microphoneToggle.enabled ? 'Mic on' : 'Mic muted'}</span>
              </Button>
            )}

            {audioDevices.length >= 2 && (
              <div className="flex items-center gap-2">
                <label
                  htmlFor="mic-device-select"
                  className="font-mono text-xs text-[var(--ink-secondary)]"
                >
                  Input
                </label>
                <select
                  id="mic-device-select"
                  value={activeDeviceId}
                  onChange={(e) => {
                    void setActiveMediaDevice(e.target.value);
                    handleAudioDeviceChange(e.target.value);
                  }}
                  className="ui-target max-w-48 rounded-sm border border-[var(--control-border)] bg-[var(--surface)] px-2 font-mono text-xs text-[var(--ink)]"
                >
                  {audioDevices.map((dev) => (
                    <option key={dev.deviceId} value={dev.deviceId}>
                      {dev.label || `Microphone (${Track.Source.Microphone})`}
                    </option>
                  ))}
                </select>
              </div>
            )}

            <Button
              type="button"
              variant="ghost"
              onClick={() => setIsComposerOpen((prev) => !prev)}
            >
              <SlidersHorizontal className="size-4" aria-hidden="true" />
              <span>{isComposerOpen ? 'Hide text input' : 'Show text input'}</span>
            </Button>
          </div>

          <Button
            type="button"
            variant="destructive"
            disabled={!session.isConnected || isDisconnecting}
            isPending={isDisconnecting}
            onClick={handleDisconnect}
          >
            <PhoneOff className="size-4" aria-hidden="true" />
            <span>End call</span>
          </Button>
        </div>
      </div>
    </section>
  );
}
