export const USAGE_REFRESH_EVENT = 'vrb:usage-stats-refresh';

export interface ClientUsageStats {
  live_users: number | null;
  total_users: number | null;
}

export function triggerUsageStatsRefresh(): void {
  if (typeof window === 'undefined') return;
  window.dispatchEvent(new CustomEvent(USAGE_REFRESH_EVENT));
}

export function formatUsageCount(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value) || value < 0) {
    return '--';
  }
  return Math.trunc(value).toLocaleString('en-US');
}

export function mergeUsageStats(
  previous: ClientUsageStats,
  incoming: Partial<ClientUsageStats> | null | undefined
): ClientUsageStats {
  if (!incoming) return previous;
  return {
    live_users:
      typeof incoming.live_users === 'number' && Number.isFinite(incoming.live_users)
        ? Math.max(0, Math.trunc(incoming.live_users))
        : previous.live_users,
    total_users:
      typeof incoming.total_users === 'number' && Number.isFinite(incoming.total_users)
        ? Math.max(0, Math.trunc(incoming.total_users))
        : previous.total_users,
  };
}
