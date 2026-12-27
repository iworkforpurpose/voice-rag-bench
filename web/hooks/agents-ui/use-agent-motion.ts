import { useSyncExternalStore } from 'react';

export type AgentMotion = 'full' | 'calm' | 'still';
export type AgentMotionPreference = AgentMotion | 'auto';

const REDUCED_MOTION_QUERY = '(prefers-reduced-motion: reduce)';

const subscribe = (onChange: () => void) => {
  if (typeof window === 'undefined' || !window.matchMedia) return () => {};
  const media = window.matchMedia(REDUCED_MOTION_QUERY);
  media.addEventListener('change', onChange);
  return () => media.removeEventListener('change', onChange);
};

const prefersReducedMotion = () =>
  typeof window !== 'undefined' &&
  !!window.matchMedia &&
  window.matchMedia(REDUCED_MOTION_QUERY).matches;

export function useAgentMotion(preference: AgentMotionPreference = 'auto'): AgentMotion {
  const reduced = useSyncExternalStore(subscribe, prefersReducedMotion, () => false);
  if (preference !== 'auto') return preference;
  return reduced ? 'still' : 'full';
}
