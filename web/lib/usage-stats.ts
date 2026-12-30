import { type ParticipantInfo, RoomServiceClient } from 'livekit-server-sdk';
import { createHmac, randomUUID } from 'node:crypto';
import { getUpstashEnvStatus, runUpstashPipeline } from '@/lib/upstash-rest';

// From livekit.ParticipantInfo.Kind protobuf enum (0=STANDARD, 1=INGRESS, 2=EGRESS, 3=SIP, 4=AGENT).
const NON_HUMAN_PARTICIPANT_KINDS = new Set<number>([1, 2, 4]);

export const TALKED_USERS_KEY = 'vrb:stats:talked_users';
export const LIVE_CACHE_KEY = 'vrb:stats:live_cache';
export const CALLER_COOKIE_HTTP = 'vrb_uid';
export const CALLER_COOKIE_HTTPS = '__Host-vrb_uid';

const LIVE_CACHE_TTL_SECONDS = 5;
const LIVE_CACHE_TTL_MS = LIVE_CACHE_TTL_SECONDS * 1000;
const MAX_DETAIL_ROOMS = 25;
const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

export interface UsageStatsPayload {
  live_users: number | null;
  total_users: number | null;
  updated_at: string;
  live_source: 'livekit' | 'unavailable';
  total_source: 'upstash' | 'unavailable';
}

export interface CallerIdentityResult {
  userHash: string;
  setCookieHeader: string | null;
}

interface LiveSnapshotCache {
  liveUsers: number;
  expiresAtMs: number;
}

interface StatsMemoryState {
  liveCache: LiveSnapshotCache | null;
  inFlightLive: Promise<number | null> | null;
}

function getStatsState(): StatsMemoryState {
  const globalObj = globalThis as typeof globalThis & {
    __voiceRagUsageStatsState?: StatsMemoryState;
  };
  if (!globalObj.__voiceRagUsageStatsState) {
    globalObj.__voiceRagUsageStatsState = {
      liveCache: null,
      inFlightLive: null,
    };
  }
  return globalObj.__voiceRagUsageStatsState;
}

/** Clear cached live-user snapshots (intended for unit tests). */
export function resetUsageStatsCacheForTests(): void {
  const state = getStatsState();
  state.liveCache = null;
  state.inFlightLive = null;
}

function parseCookies(cookieHeader: string | null): Map<string, string> {
  const cookies = new Map<string, string>();
  if (!cookieHeader) return cookies;
  for (const part of cookieHeader.split(';')) {
    const eqIdx = part.indexOf('=');
    if (eqIdx <= 0) continue;
    const key = part.slice(0, eqIdx).trim();
    const val = part.slice(eqIdx + 1).trim();
    if (key && val && !cookies.has(key)) {
      cookies.set(key, val);
    }
  }
  return cookies;
}

function isHttpsRequest(req: Request): boolean {
  const forwardedProto = req.headers.get('x-forwarded-proto')?.toLowerCase();
  if (forwardedProto) {
    return forwardedProto.split(',').some((part) => part.trim() === 'https');
  }
  try {
    return new URL(req.url).protocol === 'https:';
  } catch {
    return false;
  }
}

export function computeCallerUserHash(callerUid: string, apiSecret: string): string {
  return createHmac('sha256', apiSecret).update(callerUid).digest('hex').slice(0, 24);
}

/**
 * Resolve or mint an anonymous HttpOnly caller ID cookie for voice-session deduplication,
 * returning only its HMAC-SHA256 hash for signing inside LiveKit JWT metadata.
 */
export function resolveCallerIdentityCookie(req: Request, apiSecret: string): CallerIdentityResult {
  const isHttps = isHttpsRequest(req);
  const targetCookieName = isHttps ? CALLER_COOKIE_HTTPS : CALLER_COOKIE_HTTP;
  const cookies = parseCookies(req.headers.get('cookie'));

  const hostCookie = cookies.get(CALLER_COOKIE_HTTPS);
  const httpCookie = cookies.get(CALLER_COOKIE_HTTP);
  const existingUid =
    (hostCookie && UUID_RE.test(hostCookie) && hostCookie) ||
    (httpCookie && UUID_RE.test(httpCookie) && httpCookie) ||
    null;

  const uid = existingUid ?? randomUUID();
  const needsSetCookie = !existingUid || (isHttps && (!hostCookie || !UUID_RE.test(hostCookie)));

  const setCookieHeader = needsSetCookie
    ? [
        `${targetCookieName}=${uid}`,
        'Path=/',
        'HttpOnly',
        'SameSite=Lax',
        'Max-Age=31536000',
        ...(isHttps ? ['Secure'] : []),
      ].join('; ')
    : null;

  return {
    userHash: computeCallerUserHash(uid, apiSecret),
    setCookieHeader,
  };
}

export interface LiveRoomReader {
  countActiveVoiceUsers(): Promise<number>;
}

function isHumanParticipantKind(kind: ParticipantInfo['kind'] | number | undefined): boolean {
  if (kind === undefined || kind === null) return true;
  return !NON_HUMAN_PARTICIPANT_KINDS.has(Number(kind));
}

export function createLiveKitRoomReader(): LiveRoomReader | null {
  const url = process.env.LIVEKIT_URL?.trim();
  const apiKey = process.env.LIVEKIT_API_KEY?.trim();
  const apiSecret = process.env.LIVEKIT_API_SECRET?.trim();
  if (!url || !apiKey || !apiSecret) {
    return null;
  }

  const client = new RoomServiceClient(url, apiKey, apiSecret, {
    requestTimeout: 3,
    failover: false,
  });

  return {
    async countActiveVoiceUsers(): Promise<number> {
      const rooms = await client.listRooms();
      // LiveKit leaves recently vacated rooms open during departureTimeout with numParticipants === 0.
      const activeRooms = rooms.filter((room) => room.numParticipants > 0);
      if (activeRooms.length === 0) {
        return 0;
      }

      const detailedRooms = activeRooms.slice(0, MAX_DETAIL_ROOMS);
      const participantResults = await Promise.allSettled(
        detailedRooms.map((room) => client.listParticipants(room.name))
      );

      let humanCount = 0;
      let anySuccess = false;
      let firstError: unknown = null;
      for (const outcome of participantResults) {
        if (outcome.status === 'fulfilled') {
          anySuccess = true;
          for (const participant of outcome.value) {
            if (isHumanParticipantKind(participant.kind)) {
              humanCount += 1;
            }
          }
        } else if (firstError === null) {
          firstError = outcome.reason;
        }
      }

      if (!anySuccess && firstError !== null) {
        throw firstError;
      }

      for (const overflowRoom of activeRooms.slice(MAX_DETAIL_ROOMS)) {
        humanCount += Math.max(0, overflowRoom.numParticipants - 1);
      }

      return humanCount;
    },
  };
}

function parseCachedLiveUsers(raw: unknown, nowMs: number): number | null {
  if (typeof raw !== 'string' || !raw.trim()) {
    return null;
  }
  try {
    const parsed = JSON.parse(raw) as { live_users?: unknown; ts?: unknown };
    if (
      typeof parsed.live_users === 'number' &&
      Number.isFinite(parsed.live_users) &&
      parsed.live_users >= 0 &&
      typeof parsed.ts === 'number' &&
      nowMs - parsed.ts <= LIVE_CACHE_TTL_MS
    ) {
      return Math.trunc(parsed.live_users);
    }
  } catch {
    return null;
  }
  return null;
}

export async function getUsageStats(options?: {
  nowMs?: number;
  roomReader?: LiveRoomReader | null;
}): Promise<UsageStatsPayload> {
  const nowMs = options?.nowMs ?? Date.now();
  const state = getStatsState();
  const { config: upstash } = getUpstashEnvStatus();

  let totalUsers: number | null = null;
  let totalSource: UsageStatsPayload['total_source'] = 'unavailable';
  let liveUsers: number | null = null;
  let liveSource: UsageStatsPayload['live_source'] = 'unavailable';

  if (upstash) {
    try {
      const results = await runUpstashPipeline(upstash.url, upstash.token, [
        ['SCARD', TALKED_USERS_KEY],
        ['GET', LIVE_CACHE_KEY],
      ]);
      const scardItem = results[0];
      if (!scardItem?.error) {
        const parsedTotal = Number(scardItem?.result);
        if (Number.isFinite(parsedTotal) && parsedTotal >= 0) {
          totalUsers = Math.trunc(parsedTotal);
          totalSource = 'upstash';
        }
      }

      const cacheItem = results[1];
      if (!cacheItem?.error) {
        const cachedLive = parseCachedLiveUsers(cacheItem?.result, nowMs);
        if (cachedLive !== null) {
          liveUsers = cachedLive;
          liveSource = 'livekit';
        }
      }
    } catch (error) {
      console.warn('[usage-stats] Upstash REST read failed:', error);
    }
  }

  if (liveUsers === null && state.liveCache && state.liveCache.expiresAtMs > nowMs) {
    liveUsers = state.liveCache.liveUsers;
    liveSource = 'livekit';
  }

  if (liveUsers === null) {
    const roomReader =
      options?.roomReader !== undefined ? options.roomReader : createLiveKitRoomReader();
    if (roomReader) {
      if (!state.inFlightLive) {
        state.inFlightLive = (async () => {
          try {
            const count = await roomReader.countActiveVoiceUsers();
            const safeCount = Math.max(0, Math.trunc(count));
            const cacheNowMs = options?.nowMs !== undefined ? nowMs : Date.now();
            state.liveCache = {
              liveUsers: safeCount,
              expiresAtMs: cacheNowMs + LIVE_CACHE_TTL_MS,
            };
            if (upstash) {
              const snapshot = JSON.stringify({
                live_users: safeCount,
                ts: cacheNowMs,
              });
              await runUpstashPipeline(upstash.url, upstash.token, [
                ['SET', LIVE_CACHE_KEY, snapshot, 'EX', String(LIVE_CACHE_TTL_SECONDS)],
              ]).catch((err) => {
                console.warn('[usage-stats] Failed to cache live snapshot in Upstash:', err);
              });
            }
            return safeCount;
          } catch (error) {
            console.warn('[usage-stats] LiveKit room count failed:', error);
            return null;
          } finally {
            state.inFlightLive = null;
          }
        })();
      }
      const refreshed = await state.inFlightLive;
      if (refreshed !== null) {
        liveUsers = refreshed;
        liveSource = 'livekit';
      }
    }
  }

  return {
    live_users: liveUsers,
    total_users: totalUsers,
    updated_at: new Date(nowMs).toISOString(),
    live_source: liveSource,
    total_source: totalSource,
  };
}
