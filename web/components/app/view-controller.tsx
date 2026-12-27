'use client';

import { useCallback } from 'react';
import { useSessionContext } from '@livekit/components-react';
import { PlaygroundSessionView } from '@/components/app/playground-session-view';
import { WelcomeView } from '@/components/app/welcome-view';
import type { SamplePrompt } from '@/lib/playground-types';

interface ViewControllerProps {
  selectedPrompt: SamplePrompt | null;
  onSelectPrompt: (prompt: SamplePrompt | null) => void;
  startError: string | null;
  isStarting: boolean;
  onStartCall: () => void;
  onSessionEnded: () => void;
}

export function ViewController({
  selectedPrompt,
  onSelectPrompt,
  startError,
  isStarting,
  onStartCall,
  onSessionEnded,
}: ViewControllerProps) {
  const { isConnected } = useSessionContext();
  const handleQueuedPromptConsumed = useCallback(() => {
    onSelectPrompt(null);
  }, [onSelectPrompt]);

  return (
    <PlaygroundSessionView
      isConnected={isConnected}
      queuedPrompt={selectedPrompt}
      onQueuedPromptConsumed={handleQueuedPromptConsumed}
      onSessionEnded={onSessionEnded}
      selectedPrompt={selectedPrompt}
      onSelectPrompt={onSelectPrompt}
      startError={startError}
      isStarting={isStarting}
      onStartCall={onStartCall}
      welcomeView={
        <WelcomeView
          selectedPrompt={selectedPrompt}
          onSelectPrompt={onSelectPrompt}
          startError={startError}
          isStarting={isStarting}
          onStartCall={onStartCall}
        />
      }
    />
  );
}
