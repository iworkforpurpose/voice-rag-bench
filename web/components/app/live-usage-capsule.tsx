'use client';

import { useEffect, useState } from 'react';
import { cn } from '@/lib/shadcn/utils';
import {
  type ClientUsageStats,
  USAGE_REFRESH_EVENT,
  formatUsageCount,
  mergeUsageStats,
} from '@/lib/usage-stats-client';

const POLL_INTERVAL_MS = 15_000;

interface LiveUsageCapsuleProps {
  className?: string;
}

export function LiveUsageCapsule({ className }: LiveUsageCapsuleProps) {
  const [stats, setStats] = useState<ClientUsageStats>({
    live_users: null,
    total_users: null,
  });

  useEffect(() => {
    let cancelled = false;
    let activeController: AbortController | null = null;

    const loadStats = async () => {
      if (document.visibilityState === 'hidden') return;
      activeController?.abort();
      const controller = new AbortController();
      activeController = controller;

      try {
        const response = await fetch('/api/stats', {
          method: 'GET',
          cache: 'no-store',
          priority: 'low',
          signal: controller.signal,
        } as RequestInit & { priority?: 'low' | 'high' | 'auto' });
        if (!response.ok) return;
        const payload = (await response.json()) as Partial<ClientUsageStats>;
        if (!cancelled) {
          setStats((prev) => mergeUsageStats(prev, payload));
        }
      } catch {
        // Keep last known values across transient network/abort interruptions.
      }
    };

    void loadStats();

    const intervalId = window.setInterval(() => {
      void loadStats();
    }, POLL_INTERVAL_MS);

    const handleVisibility = () => {
      if (document.visibilityState === 'visible') {
        void loadStats();
      }
    };

    const handleRefresh = () => {
      void loadStats();
    };

    document.addEventListener('visibilitychange', handleVisibility);
    window.addEventListener(USAGE_REFRESH_EVENT, handleRefresh);

    return () => {
      cancelled = true;
      activeController?.abort();
      window.clearInterval(intervalId);
      document.removeEventListener('visibilitychange', handleVisibility);
      window.removeEventListener(USAGE_REFRESH_EVENT, handleRefresh);
    };
  }, []);

  const isLiveActive = (stats.live_users ?? 0) > 0;
  const liveText = formatUsageCount(stats.live_users);
  const totalText = formatUsageCount(stats.total_users);

  return (
    <div
      data-testid="live-usage-capsule"
      title="Active voice callers right now and total unique users who have talked to the voice agent"
      className={cn(
        'inline-flex items-center gap-2 rounded-full border border-[var(--hairline)] bg-[var(--surface-inset)] px-3 py-1 font-mono text-xs text-[var(--ink-secondary)] tabular-nums',
        className
      )}
    >
      <span className="sr-only">
        Active voice callers now: {liveText}. Total unique users who talked to the voice agent:{' '}
        {totalText}.
      </span>
      <span className="inline-flex items-center gap-1.5" aria-hidden="true">
        <span
          className={cn(
            'size-2 shrink-0 rounded-full',
            isLiveActive
              ? 'ui-pulse-reduced animate-pulse bg-[var(--status-ok)]'
              : 'bg-[var(--ink-muted)] opacity-55'
          )}
        />
        <span>
          <strong className="font-semibold text-[var(--ink)]">{liveText}</strong> live
        </span>
      </span>
      <span aria-hidden="true" className="text-[var(--control-border)] opacity-50">
        /
      </span>
      <span aria-hidden="true">
        <strong className="font-semibold text-[var(--ink)]">{totalText}</strong> users
      </span>
    </div>
  );
}
