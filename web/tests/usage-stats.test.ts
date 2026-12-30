import { TokenVerifier } from 'livekit-server-sdk';
import assert from 'node:assert/strict';
import test from 'node:test';
import { GET as getStatsRoute } from '@/app/api/stats/route';
import { POST as postTokenRoute } from '@/app/api/token/route';
import { resetInMemoryRateLimitStore } from '@/lib/token-guard';
import {
  CALLER_COOKIE_HTTP,
  CALLER_COOKIE_HTTPS,
  LIVE_CACHE_KEY,
  TALKED_USERS_KEY,
  computeCallerUserHash,
  getUsageStats,
  resetUsageStatsCacheForTests,
  resolveCallerIdentityCookie,
} from '@/lib/usage-stats';
import { formatUsageCount, mergeUsageStats } from '@/lib/usage-stats-client';

const ENV_KEYS = [
  'UPSTASH_REDIS_REST_URL',
  'UPSTASH_REDIS_REST_TOKEN',
  'LIVEKIT_URL',
  'LIVEKIT_API_KEY',
  'LIVEKIT_API_SECRET',
  'AGENT_NAME',
] as const;

function withEnv(
  overrides: Partial<Record<(typeof ENV_KEYS)[number], string | undefined>>
): () => void {
  const previous = new Map<string, string | undefined>();
  for (const key of ENV_KEYS) {
    previous.set(key, process.env[key]);
  }
  for (const [key, value] of Object.entries(overrides)) {
    if (value === undefined) {
      delete process.env[key];
    } else {
      process.env[key] = value;
    }
  }
  return () => {
    for (const [key, value] of previous.entries()) {
      if (value === undefined) {
        delete process.env[key];
      } else {
        process.env[key] = value;
      }
    }
  };
}

test('resolveCallerIdentityCookie sets __Host- on HTTPS, plain cookie on localhost HTTP, and keeps UUID stable', () => {
  const secret = 'test-api-secret-at-least-32-chars-long';
  const httpsReq = new Request('https://voice-rag-bench.vercel.app/api/token', {
    method: 'POST',
  });
  const firstHttps = resolveCallerIdentityCookie(httpsReq, secret);
  assert.ok(firstHttps.setCookieHeader);
  assert.match(firstHttps.setCookieHeader, new RegExp(`^${CALLER_COOKIE_HTTPS}=`));
  assert.match(firstHttps.setCookieHeader, /HttpOnly/);
  assert.match(firstHttps.setCookieHeader, /SameSite=Lax/);
  assert.match(firstHttps.setCookieHeader, /Secure/);

  const uid = firstHttps.setCookieHeader.split(';')[0].split('=')[1];
  const repeatHttps = resolveCallerIdentityCookie(
    new Request('https://voice-rag-bench.vercel.app/api/token', {
      method: 'POST',
      headers: { cookie: `${CALLER_COOKIE_HTTPS}=${uid}` },
    }),
    secret
  );
  assert.equal(repeatHttps.userHash, firstHttps.userHash);
  assert.equal(repeatHttps.setCookieHeader, null);

  // Local HTTP uses non-__Host- cookie without Secure so browsers persist it on localhost.
  const localHttp = resolveCallerIdentityCookie(
    new Request('http://localhost:3000/api/token', { method: 'POST' }),
    secret
  );
  assert.ok(localHttp.setCookieHeader);
  assert.match(localHttp.setCookieHeader, new RegExp(`^${CALLER_COOKIE_HTTP}=`));
  assert.doesNotMatch(localHttp.setCookieHeader, /Secure/);

  // Malformed cookie value is discarded and replaced cleanly.
  const invalidReq = new Request('https://voice-rag-bench.vercel.app/api/token', {
    method: 'POST',
    headers: { cookie: `${CALLER_COOKIE_HTTPS}=not-a-uuid` },
  });
  const replaced = resolveCallerIdentityCookie(invalidReq, secret);
  assert.ok(replaced.setCookieHeader);
});

test('POST /api/token embeds signed user_hash metadata inside LiveKit JWT and sets caller cookie', async () => {
  resetInMemoryRateLimitStore();
  const secret = 'test-livekit-secret-value-at-least-32-chars';
  const existingUid = '11111111-2222-4333-8444-555555555555';
  const restore = withEnv({
    UPSTASH_REDIS_REST_URL: undefined,
    UPSTASH_REDIS_REST_TOKEN: undefined,
    LIVEKIT_URL: 'wss://example.livekit.cloud',
    LIVEKIT_API_KEY: 'lk_test_key',
    LIVEKIT_API_SECRET: secret,
    AGENT_NAME: 'voice-rag-agent',
  });

  try {
    const req = new Request('https://voice-rag-bench.vercel.app/api/token', {
      method: 'POST',
      headers: {
        'x-forwarded-proto': 'https',
        cookie: `${CALLER_COOKIE_HTTPS}=${existingUid}`,
      },
    });
    const res = await postTokenRoute(req);
    assert.equal(res.status, 200);
    assert.equal(res.headers.get('set-cookie'), null);

    const json = (await res.json()) as { participantToken: string };
    const verifier = new TokenVerifier('lk_test_key', secret);
    const grants = await verifier.verify(json.participantToken);
    const parsedMeta = JSON.parse(grants.metadata ?? '{}') as { user_hash?: string };
    assert.equal(parsedMeta.user_hash, computeCallerUserHash(existingUid, secret));
  } finally {
    restore();
  }
});

test('getUsageStats batches Upstash SCARD + snapshot cache and coalesces concurrent LiveKit reads', async () => {
  resetUsageStatsCacheForTests();
  const restore = withEnv({
    UPSTASH_REDIS_REST_URL: 'https://upstash.example',
    UPSTASH_REDIS_REST_TOKEN: 'rest-token',
    LIVEKIT_URL: undefined,
    LIVEKIT_API_KEY: undefined,
    LIVEKIT_API_SECRET: undefined,
  });

  const originalFetch = globalThis.fetch;
  const pipelineCalls: Array<Array<Array<string | number>>> = [];
  let cachedSnapshot: string | null = null;
  let roomReads = 0;

  globalThis.fetch = (async (_input: string | URL | Request, init?: RequestInit) => {
    const cmds = JSON.parse(String(init?.body ?? '[]')) as Array<Array<string | number>>;
    pipelineCalls.push(cmds);
    return new Response(
      JSON.stringify(
        cmds.map((cmd) => {
          if (cmd[0] === 'SCARD' && cmd[1] === TALKED_USERS_KEY) {
            return { result: 42 };
          }
          if (cmd[0] === 'GET' && cmd[1] === LIVE_CACHE_KEY) {
            return { result: cachedSnapshot };
          }
          if (cmd[0] === 'SET' && cmd[1] === LIVE_CACHE_KEY) {
            cachedSnapshot = String(cmd[2]);
            return { result: 'OK' };
          }
          return { result: null };
        })
      ),
      { status: 200 }
    );
  }) as typeof fetch;

  const fakeReader = {
    async countActiveVoiceUsers(): Promise<number> {
      roomReads += 1;
      await new Promise((resolve) => setTimeout(resolve, 25));
      return 3;
    },
  };

  try {
    // Two concurrent cold requests trigger only 1 LiveKit room read.
    const [r1, r2] = await Promise.all([
      getUsageStats({ nowMs: 100_000, roomReader: fakeReader }),
      getUsageStats({ nowMs: 100_000, roomReader: fakeReader }),
    ]);
    assert.equal(roomReads, 1);
    assert.equal(r1.live_users, 3);
    assert.equal(r1.total_users, 42);
    assert.equal(r2.live_users, 3);
    assert.equal(r2.total_users, 42);

    // Subsequent call within TTL uses Redis/memory snapshot with zero LiveKit RPCs.
    const r3 = await getUsageStats({ nowMs: 102_000, roomReader: fakeReader });
    assert.equal(roomReads, 1);
    assert.equal(r3.live_users, 3);
    assert.equal(r3.total_users, 42);
    assert.ok(pipelineCalls.length >= 2);
  } finally {
    globalThis.fetch = originalFetch;
    restore();
  }
});

test('GET /api/stats degrades gracefully to null instead of fake zeroes on upstream failures', async () => {
  resetUsageStatsCacheForTests();
  const restore = withEnv({
    UPSTASH_REDIS_REST_URL: 'https://upstash.example',
    UPSTASH_REDIS_REST_TOKEN: 'rest-token',
    LIVEKIT_URL: undefined,
    LIVEKIT_API_KEY: undefined,
    LIVEKIT_API_SECRET: undefined,
  });

  const originalFetch = globalThis.fetch;
  globalThis.fetch = (async () => new Response('down', { status: 503 })) as typeof fetch;

  try {
    const res = await getStatsRoute();
    assert.equal(res.status, 200);
    assert.equal(res.headers.get('cache-control'), 'no-store');
    const payload = (await res.json()) as {
      live_users: number | null;
      total_users: number | null;
      live_source: string;
      total_source: string;
    };
    assert.equal(payload.live_users, null);
    assert.equal(payload.total_users, null);
    assert.equal(payload.live_source, 'unavailable');
    assert.equal(payload.total_source, 'unavailable');
  } finally {
    globalThis.fetch = originalFetch;
    restore();
  }
});

test('usage-stats-client preserves previous values on degraded polls and formats counts cleanly', () => {
  assert.equal(formatUsageCount(null), '--');
  assert.equal(formatUsageCount(-1), '--');
  assert.equal(formatUsageCount(0), '0');
  assert.equal(formatUsageCount(1234), '1,234');

  const initial = { live_users: 2, total_users: 57 };
  assert.deepEqual(mergeUsageStats(initial, { live_users: null, total_users: null }), initial);
  assert.deepEqual(mergeUsageStats(initial, { live_users: 1, total_users: 58 }), {
    live_users: 1,
    total_users: 58,
  });
});
