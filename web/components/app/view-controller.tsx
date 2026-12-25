'use client';

import { useTheme } from 'next-themes';
import { AnimatePresence, motion } from 'motion/react';
import { useSessionContext } from '@livekit/components-react';
import { PlaygroundSessionView } from '@/components/app/playground-session-view';
import { WelcomeView } from '@/components/app/welcome-view';
import type { SamplePrompt, TokenAvatarMeta } from '@/lib/playground-types';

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
  avatarEnabled: boolean;
  onAvatarEnabledChange: (enabled: boolean) => void;
  selectedPrompt: SamplePrompt | null;
  onSelectPrompt: (prompt: SamplePrompt | null) => void;
  tokenAvatarMeta: TokenAvatarMeta | null;
  startError: string | null;
  isStarting: boolean;
  onStartCall: () => void;
  onSessionEnded: () => void;
}

export function ViewController({
  isVideoInputSupported,
  avatarEnabled,
  onAvatarEnabledChange,
  selectedPrompt,
  onSelectPrompt,
  tokenAvatarMeta,
  startError,
  isStarting,
  onStartCall,
  onSessionEnded,
}: ViewControllerProps) {
  const { isConnected } = useSessionContext();
  const { resolvedTheme } = useTheme();

  return (
    <AnimatePresence mode="wait">
      {!isConnected && (
        <MotionWelcomeView
          key="welcome"
          {...VIEW_MOTION_PROPS}
          avatarEnabled={avatarEnabled}
          onAvatarEnabledChange={onAvatarEnabledChange}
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
          tokenAvatarMeta={tokenAvatarMeta}
          queuedPrompt={selectedPrompt}
          onQueuedPromptConsumed={() => onSelectPrompt(null)}
          onSessionEnded={onSessionEnded}
        />
      )}
    </AnimatePresence>
  );
}
