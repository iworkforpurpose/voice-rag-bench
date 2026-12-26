import assert from 'node:assert/strict';
import test from 'node:test';
import { POST } from '@/app/api/token/route';
import { checkIpRateLimit, extractClientIp, resetInMemoryRateLimitStore } from '@/lib/token-guard';

const ENV_KEYS = [
  'UPSTASH_REDIS_REST_URL',
  'UPSTASH_REDIS_REST_TOKEN',
  'TOKEN_RATE_LIMIT_MAX',
  'TOKEN_RATE_LIMIT_WINDOW_MS',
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

test('extractClientIp prefers trusted proxy headers over spoofable x-forwarded-for', () => {
  const vercelReq = new Request('http://localhost/api/token', {
    headers: {
      'x-forwarded-for': '1.2.3.4, 5.6.7.8',
      'x-real-ip': '198.51.100.7',
      'x-vercel-forwarded-for': '203.0.113.9',
    },
  });
  assert.equal(extractClientIp(vercelReq), '203.0.113.9');

  const realIpReq = new Request('http://localhost/api/token', {
    headers: {
      'x-forwarded-for': '1.2.3.4',
      'x-real-ip': '198.51.100.7',
    },
  });
  assert.equal(extractClientIp(realIpReq), '198.51.100.7');

  const xffRightMostReq = new Request('http://localhost/api/token', {
    headers: {
      'x-forwarded-for': '1.2.3.4, 198.51.100.22',
    },
  });
  assert.equal(extractClientIp(xffRightMostReq), '198.51.100.22');

  const localReq = new Request('http://localhost/api/token');
  assert.equal(extractClientIp(localReq), 'unknown');
});

test('checkIpRateLimit enforces sliding window in-memory when Upstash is not configured', async () => {
  resetInMemoryRateLimitStore();
  const restore = withEnv({
    UPSTASH_REDIS_REST_URL: undefined,
    UPSTASH_REDIS_REST_TOKEN: undefined,
    TOKEN_RATE_LIMIT_MAX: '2',
    TOKEN_RATE_LIMIT_WINDOW_MS: '60000',
  });
  try {
    const first = await checkIpRateLimit('203.0.113.10', 1_000);
    assert.deepEqual(first, { allowed: true, remaining: 1, retryAfterSeconds: 0 });

    const second = await checkIpRateLimit('203.0.113.10', 2_000);
    assert.deepEqual(second, { allowed: true, remaining: 0, retryAfterSeconds: 0 });

    const blocked = await checkIpRateLimit('203.0.113.10', 3_000);
    assert.equal(blocked.allowed, false);
    assert.equal(blocked.remaining, 0);
    assert.equal(blocked.retryAfterSeconds, 58);

    const reset = await checkIpRateLimit('203.0.113.10', 62_000);
    assert.deepEqual(reset, { allowed: true, remaining: 1, retryAfterSeconds: 0 });
  } finally {
    restore();
  }
});

test('checkIpRateLimit uses Upstash REST pipeline and removes blocked attempts via ZREM', async () => {
  resetInMemoryRateLimitStore();
  const restore = withEnv({
    UPSTASH_REDIS_REST_URL: 'https://upstash.example/',
    UPSTASH_REDIS_REST_TOKEN: 'secret-rest-token',
    TOKEN_RATE_LIMIT_MAX: '2',
    TOKEN_RATE_LIMIT_WINDOW_MS: '60000',
  });
  const originalFetch = globalThis.fetch;
  const fetchCalls: Array<{ url: string; body: unknown; auth: string | null }> = [];
  let simulatedCount = 0;

  globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
    const url = String(input);
    const body = JSON.parse(String(init?.body ?? '[]')) as string[][];
    const headers = new Headers(init?.headers);
    fetchCalls.push({ url, body, auth: headers.get('authorization') });

    if (body[0]?.[0] === 'ZREM') {
      simulatedCount = Math.max(0, simulatedCount - 1);
      return new Response(JSON.stringify([{ result: 1 }]), { status: 200 });
    }

    simulatedCount += 1;
    return new Response(
      JSON.stringify([
        { result: 0 },
        { result: 1 },
        { result: simulatedCount },
        { result: ['1000:id', '1000'] },
        { result: 1 },
      ]),
      { status: 200 }
    );
  }) as typeof fetch;

  try {
    const r1 = await checkIpRateLimit('198.51.100.44', 5_000);
    assert.deepEqual(r1, { allowed: true, remaining: 1, retryAfterSeconds: 0 });

    const r2 = await checkIpRateLimit('198.51.100.44', 6_000);
    assert.deepEqual(r2, { allowed: true, remaining: 0, retryAfterSeconds: 0 });

    const r3 = await checkIpRateLimit('198.51.100.44', 7_000);
    assert.equal(r3.allowed, false);
    assert.equal(r3.remaining, 0);
    assert.equal(r3.retryAfterSeconds, 54);

    assert.equal(fetchCalls[0]?.url, 'https://upstash.example/pipeline');
    assert.equal(fetchCalls[0]?.auth, 'Bearer secret-rest-token');
    assert.equal(
      fetchCalls.at(-1)?.body && (fetchCalls.at(-1)?.body as string[][])[0]?.[0],
      'ZREM'
    );
  } finally {
    globalThis.fetch = originalFetch;
    restore();
  }
});

test('checkIpRateLimit falls back to in-memory limiter when Upstash fails', async () => {
  resetInMemoryRateLimitStore();
  const restore = withEnv({
    UPSTASH_REDIS_REST_URL: 'https://upstash.example',
    UPSTASH_REDIS_REST_TOKEN: 'secret-rest-token',
    TOKEN_RATE_LIMIT_MAX: '1',
    TOKEN_RATE_LIMIT_WINDOW_MS: '60000',
  });
  const originalFetch = globalThis.fetch;
  globalThis.fetch = (async () => new Response('down', { status: 503 })) as typeof fetch;

  try {
    const first = await checkIpRateLimit('198.51.100.99', 10_000);
    assert.equal(first.allowed, true);
    const second = await checkIpRateLimit('198.51.100.99', 11_000);
    assert.equal(second.allowed, false);
  } finally {
    globalThis.fetch = originalFetch;
    restore();
  }
});

test('POST /api/token enforces rate limit and sanitizes 500 error responses', async () => {
  resetInMemoryRateLimitStore();
  const restore = withEnv({
    UPSTASH_REDIS_REST_URL: undefined,
    UPSTASH_REDIS_REST_TOKEN: undefined,
    TOKEN_RATE_LIMIT_MAX: '1',
    TOKEN_RATE_LIMIT_WINDOW_MS: '60000',
    LIVEKIT_URL: undefined,
    LIVEKIT_API_KEY: undefined,
    LIVEKIT_API_SECRET: undefined,
  });

  try {
    const req1 = new Request('http://localhost/api/token', {
      method: 'POST',
      headers: {
        'x-vercel-forwarded-for': '203.0.113.77',
      },
    });
    const res1 = await POST(req1);
    assert.equal(res1.status, 500);
    assert.equal(res1.headers.get('cache-control'), 'no-store');
    const body1 = (await res1.json()) as { error?: string };
    assert.deepEqual(body1, { error: 'Failed to create session token' });

    const req2 = new Request('http://localhost/api/token', {
      method: 'POST',
      headers: {
        'x-vercel-forwarded-for': '203.0.113.77',
        'x-forwarded-for': '9.9.9.9',
      },
    });
    const res2 = await POST(req2);
    assert.equal(res2.status, 429);
    assert.ok(Number(res2.headers.get('retry-after')) >= 1);
  } finally {
    restore();
  }
});
