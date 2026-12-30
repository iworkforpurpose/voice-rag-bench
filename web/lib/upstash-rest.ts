export interface UpstashPipelineItem {
  result?: unknown;
  error?: string;
}

export interface UpstashConfig {
  url: string;
  token: string;
}

const DEFAULT_PIPELINE_TIMEOUT_MS = 1500;

function sanitizeSecretEnv(raw: string | undefined, envName: string): string | undefined {
  if (!raw) return undefined;
  let cleaned = raw.trim();
  if (cleaned.startsWith(`${envName}=`)) {
    cleaned = cleaned.slice(envName.length + 1).trim();
  }
  if (
    cleaned.length >= 2 &&
    cleaned[0] === cleaned.at(-1) &&
    (cleaned[0] === '"' || cleaned[0] === "'")
  ) {
    cleaned = cleaned.slice(1, -1).trim();
  }
  return cleaned || undefined;
}

export function getUpstashEnvStatus(): {
  config: UpstashConfig | null;
  hasPartial: boolean;
} {
  const url = sanitizeSecretEnv(
    process.env.UPSTASH_REDIS_REST_URL,
    'UPSTASH_REDIS_REST_URL'
  )?.replace(/\/+$/, '');
  const token = sanitizeSecretEnv(process.env.UPSTASH_REDIS_REST_TOKEN, 'UPSTASH_REDIS_REST_TOKEN');

  if (url && token) {
    return { config: { url, token }, hasPartial: false };
  }
  return { config: null, hasPartial: Boolean(url || token) };
}

export async function runUpstashPipeline(
  baseUrl: string,
  token: string,
  commands: Array<Array<string | number>>,
  timeoutMs: number = DEFAULT_PIPELINE_TIMEOUT_MS
): Promise<UpstashPipelineItem[]> {
  const response = await fetch(`${baseUrl}/pipeline`, {
    method: 'POST',
    headers: {
      Authorization: `Bearer ${token}`,
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(commands),
    cache: 'no-store',
    signal: AbortSignal.timeout(timeoutMs),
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
