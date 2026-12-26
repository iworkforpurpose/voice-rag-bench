import { randomUUID } from 'node:crypto';

export interface RateLimitResult {
  allowed: boolean;
  remaining: number;
  retryAfterSeconds: number;
}

interface GuardStore {
  ipTimestamps: Map<string, number[]>;
  loggedFallbackMode?: 'unconfigured' | 'partial';
}

interface UpstashPipelineItem {
  result?: unknown;
  error?: string;
}

const DEFAULT_RATE_LIMIT_MAX = 10;
const DEFAULT_RATE_LIMIT_WINDOW_MS = 10 * 60 * 1000;
const MAX_TRACKED_IPS = 2000;

function getGuardStore(): GuardStore {
  const globalObj = globalThis as typeof globalThis & {
    __voiceRagTokenGuardStore?: GuardStore;
  };
  if (!globalObj.__voiceRagTokenGuardStore) {
    globalObj.__voiceRagTokenGuardStore = {
      ipTimestamps: new Map<string, number[]>(),
    };
  }
  return globalObj.__voiceRagTokenGuardStore;
}

/** Reset the local in-memory rate limit store (intended for unit tests). */
export function resetInMemoryRateLimitStore(): void {
  const store = getGuardStore();
  store.ipTimestamps.clear();
  delete store.loggedFallbackMode;
}

function parsePositiveInt(raw: string | undefined, fallback: number): number {
  if (!raw) return fallback;
  const parsed = Number.parseInt(raw, 10);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : fallback;
}

function getRateLimitConfig(): { maxRequests: number; windowMs: number } {
  return {
    maxRequests: parsePositiveInt(process.env.TOKEN_RATE_LIMIT_MAX, DEFAULT_RATE_LIMIT_MAX),
    windowMs: parsePositiveInt(
      process.env.TOKEN_RATE_LIMIT_WINDOW_MS,
      DEFAULT_RATE_LIMIT_WINDOW_MS
    ),
  };
}

/**
 * Extract the client IP address without trusting client-spoofable left-most X-Forwarded-For hops.
 * Precedence: Vercel edge header -> x-real-ip -> right-most x-forwarded-for proxy hop -> "unknown".
 */
export function extractClientIp(req: Request): string {
  const vercelForwarded = req.headers.get('x-vercel-forwarded-for');
  if (vercelForwarded) {
    const first = vercelForwarded
      .split(',')
      .map((part) => part.trim())
      .find(Boolean);
    if (first) return first;
  }

  const realIp = req.headers.get('x-real-ip')?.trim();
  if (realIp) return realIp;

  const forwarded = req.headers.get('x-forwarded-for');
  if (forwarded) {
    const parts = forwarded
      .split(',')
      .map((part) => part.trim())
      .filter(Boolean);
    const rightMost = parts.at(-1);
    if (rightMost) return rightMost;
  }

  return 'unknown';
}

function checkInMemoryIpRateLimit(
  clientIp: string,
  nowMs: number,
  maxRequests: number,
  windowMs: number
): RateLimitResult {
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

async function runUpstashPipeline(
  baseUrl: string,
  token: string,
  commands: string[][]
): Promise<UpstashPipelineItem[]> {
  const response = await fetch(`${baseUrl}/pipeline`, {
    method: 'POST',
    headers: {
      Authorization: `Bearer ${token}`,
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(commands),
    cache: 'no-store',
  });

  if (!response.ok) {
    throw new Error(`Upstash REST pipeline failed with HTTP ${response.status}`);
  }

  const payload = (await response.json()) as unknown;
  if (!Array.isArray(payload)) {
    throw new Error('Unexpected Upstash REST pipeline response payload');
  }
  return payload as UpstashPipelineItem[];
}

async function checkUpstashSlidingWindow(
  baseUrl: string,
  token: string,
  clientIp: string,
  nowMs: number,
  maxRequests: number,
  windowMs: number
): Promise<RateLimitResult> {
  const key = `ratelimit:token:${clientIp}`;
  const cutoff = nowMs - windowMs;
  const member = `${nowMs}:${randomUUID()}`;

  const results = await runUpstashPipeline(baseUrl, token, [
    ['ZREMRANGEBYSCORE', key, '-inf', String(cutoff)],
    ['ZADD', key, String(nowMs), member],
    ['ZCARD', key],
    ['ZRANGE', key, '0', '0', 'WITHSCORES'],
    ['PEXPIRE', key, String(windowMs)],
  ]);

  const errorItem = results.find((item) => item?.error);
  if (errorItem?.error) {
    throw new Error(`Upstash pipeline command error: ${errorItem.error}`);
  }

  const count = Number(results[2]?.result);
  if (!Number.isFinite(count)) {
    throw new Error('Upstash ZCARD returned a non-numeric result');
  }

  if (count > maxRequests) {
    // Remove the rejected probe so repeated blocked retries do not extend the lockout window.
    await runUpstashPipeline(baseUrl, token, [['ZREM', key, member]]).catch((err) => {
      console.warn('[token-guard] Failed to roll back rejected rate-limit entry:', err);
    });

    const zrangeResult = Array.isArray(results[3]?.result) ? results[3]?.result : [];
    const oldestScore = Number(zrangeResult[1]);
    const oldestMs = Number.isFinite(oldestScore) ? oldestScore : nowMs;
    const retryAfterSeconds = Math.max(1, Math.ceil((oldestMs + windowMs - nowMs) / 1000));
    return {
      allowed: false,
      remaining: 0,
      retryAfterSeconds,
    };
  }

  return {
    allowed: true,
    remaining: Math.max(0, maxRequests - count),
    retryAfterSeconds: 0,
  };
}

/**
 * Sliding-window IP rate limit check (default 10 requests per 10 minutes).
 * Uses Upstash Redis REST `/pipeline` globally when UPSTASH_REDIS_REST_URL and
 * UPSTASH_REDIS_REST_TOKEN are set, falling back to an in-memory sliding window locally.
 */
export async function checkIpRateLimit(
  clientIp: string,
  nowMs: number = Date.now()
): Promise<RateLimitResult> {
  const { maxRequests, windowMs } = getRateLimitConfig();
  const upstashUrl = process.env.UPSTASH_REDIS_REST_URL?.trim().replace(/\/+$/, '');
  const upstashToken = process.env.UPSTASH_REDIS_REST_TOKEN?.trim();

  if (upstashUrl && upstashToken) {
    try {
      return await checkUpstashSlidingWindow(
        upstashUrl,
        upstashToken,
        clientIp,
        nowMs,
        maxRequests,
        windowMs
      );
    } catch (error) {
      console.warn('[token-guard] Upstash rate limit check failed; falling back to memory:', error);
    }
  } else {
    const store = getGuardStore();
    const hasPartial = Boolean(upstashUrl || upstashToken);
    if (hasPartial && store.loggedFallbackMode !== 'partial') {
      store.loggedFallbackMode = 'partial';
      console.warn(
        '[token-guard] Only one Upstash env var is set; using in-memory rate limiter fallback.'
      );
    } else if (!hasPartial && !store.loggedFallbackMode) {
      store.loggedFallbackMode = 'unconfigured';
      console.info(
        '[token-guard] UPSTASH_REDIS_REST_URL/TOKEN not configured; using in-memory rate limiter.'
      );
    }
  }

  return checkInMemoryIpRateLimit(clientIp, nowMs, maxRequests, windowMs);
}
