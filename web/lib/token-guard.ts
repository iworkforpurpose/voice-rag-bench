export interface RateLimitResult {
  allowed: boolean;
  remaining: number;
  retryAfterSeconds: number;
}

export interface AvatarCapResult {
  avatarEnabled: boolean;
  avatarDowngraded: boolean;
  downgradeReason: string | null;
  remainingToday: number;
  dailyCap: number;
}

interface GuardStore {
  ipTimestamps: Map<string, number[]>;
  avatarDailyCounts: Map<string, number>;
}

const DEFAULT_RATE_LIMIT_MAX = 10;
const DEFAULT_RATE_LIMIT_WINDOW_MS = 10 * 60 * 1000;
const DEFAULT_DAILY_AVATAR_CAP = 10;
const MAX_TRACKED_IPS = 2000;

function getGuardStore(): GuardStore {
  const globalObj = globalThis as typeof globalThis & {
    __voiceRagTokenGuardStore?: GuardStore;
  };
  if (!globalObj.__voiceRagTokenGuardStore) {
    globalObj.__voiceRagTokenGuardStore = {
      ipTimestamps: new Map<string, number[]>(),
      avatarDailyCounts: new Map<string, number>(),
    };
  }
  return globalObj.__voiceRagTokenGuardStore;
}

function parsePositiveInt(raw: string | undefined, fallback: number): number {
  if (!raw) return fallback;
  const parsed = Number.parseInt(raw, 10);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : fallback;
}

/** Extract the best-effort client IP address from standard proxy headers. */
export function extractClientIp(req: Request): string {
  const forwarded = req.headers.get('x-forwarded-for');
  if (forwarded) {
    const first = forwarded.split(',')[0]?.trim();
    if (first) return first;
  }
  const realIp = req.headers.get('x-real-ip')?.trim();
  if (realIp) return realIp;
  const cfIp = req.headers.get('cf-connecting-ip')?.trim();
  if (cfIp) return cfIp;
  return 'local-client';
}

/** Sliding-window in-memory IP rate limit check (default 10 requests per 10 minutes). */
export function checkIpRateLimit(clientIp: string, nowMs: number = Date.now()): RateLimitResult {
  const maxRequests = parsePositiveInt(process.env.TOKEN_RATE_LIMIT_MAX, DEFAULT_RATE_LIMIT_MAX);
  const windowMs = parsePositiveInt(
    process.env.TOKEN_RATE_LIMIT_WINDOW_MS,
    DEFAULT_RATE_LIMIT_WINDOW_MS
  );
  const store = getGuardStore();
  const cutoff = nowMs - windowMs;

  if (store.ipTimestamps.size > MAX_TRACKED_IPS) {
    for (const [ip, timestamps] of store.ipTimestamps.entries()) {
      const recent = timestamps.filter((ts) => ts > cutoff);
      if (recent.length === 0) {
        store.ipTimestamps.delete(ip);
      } else {
        store.ipTimestamps.set(ip, recent);
      }
    }
  }

  const existing = (store.ipTimestamps.get(clientIp) ?? []).filter((ts) => ts > cutoff);
  if (existing.length >= maxRequests) {
    const oldest = existing[0] ?? nowMs;
    const retryAfterSeconds = Math.max(1, Math.ceil((oldest + windowMs - nowMs) / 1000));
    store.ipTimestamps.set(clientIp, existing);
    return {
      allowed: false,
      remaining: 0,
      retryAfterSeconds,
    };
  }

  existing.push(nowMs);
  store.ipTimestamps.set(clientIp, existing);
  return {
    allowed: true,
    remaining: Math.max(0, maxRequests - existing.length),
    retryAfterSeconds: 0,
  };
}

/** Enforce a daily Tavus avatar request cap, gracefully downgrading to Voice-Only when exceeded. */
export function applyDailyAvatarCap(
  requestedAvatar: boolean,
  now: Date = new Date()
): AvatarCapResult {
  const dailyCap = parsePositiveInt(process.env.DAILY_AVATAR_CAP, DEFAULT_DAILY_AVATAR_CAP);
  const dayKey = now.toISOString().slice(0, 10);
  const store = getGuardStore();

  for (const existingDay of store.avatarDailyCounts.keys()) {
    if (existingDay !== dayKey) {
      store.avatarDailyCounts.delete(existingDay);
    }
  }

  const usedToday = store.avatarDailyCounts.get(dayKey) ?? 0;

  if (!requestedAvatar) {
    return {
      avatarEnabled: false,
      avatarDowngraded: false,
      downgradeReason: null,
      remainingToday: Math.max(0, dailyCap - usedToday),
      dailyCap,
    };
  }

  if (usedToday >= dailyCap) {
    return {
      avatarEnabled: false,
      avatarDowngraded: true,
      downgradeReason: `Daily Tavus avatar cap (${dailyCap}/day) reached. Downgraded to Voice-Only mode.`,
      remainingToday: 0,
      dailyCap,
    };
  }

  const nextUsed = usedToday + 1;
  store.avatarDailyCounts.set(dayKey, nextUsed);
  return {
    avatarEnabled: true,
    avatarDowngraded: false,
    downgradeReason: null,
    remainingToday: Math.max(0, dailyCap - nextUsed),
    dailyCap,
  };
}
