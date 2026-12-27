'use client';

import { useCallback } from 'react';
import { useTheme } from 'next-themes';
import { AnimatePresence, motion } from 'motion/react';
import { useSessionContext } from '@livekit/components-react';
import { PlaygroundSessionView } from '@/components/app/playground-session-view';
import { WelcomeView } from '@/components/app/welcome-view';
import type { SamplePrompt } from '@/lib/playground-types';

const MotionWelcomeView = motion.create(WelcomeView);
const MotionPlaygroundSessionView = motion.create(PlaygroundSessionView);

const VIEW_MOTION_PROPS = {
  variants: {
    visible: {
      opacity: 1,
    },
    hidden: {
      opacity: 0,
    },
  },
  initial: 'hidden',
  animate: 'visible',
  exit: 'hidden',
  transition: {
    duration: 0.25,
    ease: 'linear',
  },
} as const;

interface ViewControllerProps {
  isVideoInputSupported: boolean;
  selectedPrompt: SamplePrompt | null;
  onSelectPrompt: (prompt: SamplePrompt | null) => void;
  startError: string | null;
  isStarting: boolean;
  onStartCall: () => void;
  onSessionEnded: () => void;
}

export function ViewController({
  isVideoInputSupported,
  selectedPrompt,
  onSelectPrompt,
  startError,
  isStarting,
  onStartCall,
  onSessionEnded,
}: ViewControllerProps) {
  const { isConnected } = useSessionContext();
  const { resolvedTheme } = useTheme();
  const handleQueuedPromptConsumed = useCallback(() => {
    onSelectPrompt(null);
  }, [onSelectPrompt]);

  return (
    <AnimatePresence mode="wait">
      {!isConnected && (
        <MotionWelcomeView
          key="welcome"
          {...VIEW_MOTION_PROPS}
          selectedPrompt={selectedPrompt}
          onSelectPrompt={onSelectPrompt}
          startError={startError}
          isStarting={isStarting}
          onStartCall={onStartCall}
        />
      )}
      {isConnected && (
        <MotionPlaygroundSessionView
          key="session-view"
          {...VIEW_MOTION_PROPS}
          themeMode={resolvedTheme === 'light' ? 'light' : 'dark'}
          isVideoInputSupported={isVideoInputSupported}
          queuedPrompt={selectedPrompt}
          onQueuedPromptConsumed={handleQueuedPromptConsumed}
          onSessionEnded={onSessionEnded}
        />
      )}
    </AnimatePresence>
  );
}
