'use client';

import { useMultibandTrackVolume, useVoiceAssistant } from '@livekit/components-react';
import { useAgentMotion } from '@/hooks/agents-ui/use-agent-motion';
import { cn } from '@/lib/shadcn/utils';

const BAR_COUNT = 7;
const REST_LEVELS = [0.22, 0.34, 0.5, 0.66, 0.5, 0.34, 0.22];

export function VoiceLevelMeter({ className }: { className?: string }) {
  const { state, audioTrack } = useVoiceAssistant();
  const motion = useAgentMotion('auto');
  const rawBands = useMultibandTrackVolume(audioTrack, {
    bands: BAR_COUNT,
    loPass: 100,
    hiPass: 600,
    updateInterval: 50,
  });

  const isActive = state === 'speaking' || state === 'listening';
  const levels = Array.from({ length: BAR_COUNT }, (_, idx) => {
    if (motion === 'still') {
      return state === 'speaking' ? REST_LEVELS[idx] : 0.22;
    }
    if (state === 'speaking') {
      const sample = rawBands[idx] ?? 0;
      return Math.min(1, Math.max(0.2, sample * 1.4 + 0.16));
    }
    if (state === 'thinking' || state === 'connecting' || state === 'initializing') {
      return idx === 3 ? 0.55 : 0.2;
    }
    if (state === 'listening') {
      return Math.min(0.6, Math.max(0.2, (rawBands[idx] ?? 0) * 0.8 + 0.2));
    }
    return 0.18;
  });

  return (
    <div
      role="img"
      aria-label={`Agent audio level meter (${state ?? 'idle'})`}
      className={cn('flex h-6 items-end gap-1 px-1', className)}
    >
      {levels.map((level, idx) => {
        const isPeak = isActive && level >= 0.48;
        return (
          <span
            key={idx}
            style={{ transform: `scaleY(${level.toFixed(3)})` }}
            className={cn(
              'h-5 w-[3px] origin-bottom rounded-[1px]',
              motion !== 'still' && 'transition-transform duration-75 ease-out',
              isPeak ? 'bg-[var(--accent)]' : 'bg-[var(--ink-secondary)]'
            )}
          />
        );
      })}
    </div>
  );
}
