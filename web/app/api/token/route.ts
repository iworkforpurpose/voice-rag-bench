import { NextResponse } from 'next/server';
import {
  AccessToken,
  type AccessTokenOptions,
  RoomAgentDispatch,
  RoomConfiguration,
  type VideoGrant,
} from 'livekit-server-sdk';
import { randomUUID } from 'node:crypto';
import { checkIpRateLimit, extractClientIp } from '@/lib/token-guard';
import { resolveCallerIdentityCookie } from '@/lib/usage-stats';

type ConnectionDetails = {
  serverUrl: string;
  roomName: string;
  participantName: string;
  participantToken: string;
  agentName: string;
  rate_limit_remaining: number;
  ttl_seconds: number;
};

const DEFAULT_AGENT_NAME = 'voice-rag-agent';
const TOKEN_TTL = '5m';
const TOKEN_TTL_SECONDS = 300;

export const revalidate = 0;

export async function POST(req: Request) {
  const apiKey = process.env.LIVEKIT_API_KEY;
  const apiSecret = process.env.LIVEKIT_API_SECRET;
  const livekitUrl = process.env.LIVEKIT_URL;
  const configuredAgentName = process.env.AGENT_NAME?.trim() || DEFAULT_AGENT_NAME;

  const clientIp = extractClientIp(req);
  const rateLimit = await checkIpRateLimit(clientIp);
  if (!rateLimit.allowed) {
    return NextResponse.json(
      {
        error: 'Rate limit exceeded (max 10 token requests per 10 minutes).',
        retry_after_seconds: rateLimit.retryAfterSeconds,
      },
      {
        status: 429,
        headers: {
          'Cache-Control': 'no-store',
          'Retry-After': String(rateLimit.retryAfterSeconds),
        },
      }
    );
  }

  try {
    if (!livekitUrl) {
      throw new Error('LIVEKIT_URL is not defined');
    }
    if (!apiKey) {
      throw new Error('LIVEKIT_API_KEY is not defined');
    }
    if (!apiSecret) {
      throw new Error('LIVEKIT_API_SECRET is not defined');
    }

    const body = (await req.json().catch(() => ({}))) as Record<string, unknown> | null;
    if (body !== null && (typeof body !== 'object' || Array.isArray(body))) {
      return NextResponse.json({ error: 'Invalid request body' }, { status: 400 });
    }

    let requestedRoomConfig: RoomConfiguration | undefined;
    try {
      requestedRoomConfig = body?.room_config
        ? RoomConfiguration.fromJson(body.room_config as never, { ignoreUnknownFields: true })
        : undefined;
    } catch {
      return NextResponse.json({ error: 'Invalid room configuration' }, { status: 400 });
    }

    const requestedAgent = requestedRoomConfig?.agents[0];
    if (requestedAgent) {
      if (requestedAgent.agentName && requestedAgent.agentName !== configuredAgentName) {
        return NextResponse.json({ error: 'Agent not allowed' }, { status: 400 });
      }
      if (requestedAgent.deployment) {
        return NextResponse.json({ error: 'Deployment not allowed' }, { status: 400 });
      }
    }

    const roomConfig = new RoomConfiguration({
      agents: [
        new RoomAgentDispatch({
          agentName: configuredAgentName,
        }),
      ],
    });

    const suffix = randomUUID().slice(0, 8);
    const participantName = 'user';
    const participantIdentity = `voice_rag_user_${suffix}`;
    const roomName = `voice_rag_room_${suffix}`;

    const { userHash, setCookieHeader } = resolveCallerIdentityCookie(req, apiSecret);

    const participantToken = await createParticipantToken(
      apiKey,
      apiSecret,
      {
        identity: participantIdentity,
        name: participantName,
        metadata: JSON.stringify({ user_hash: userHash }),
      },
      roomName,
      roomConfig
    );

    const data: ConnectionDetails = {
      serverUrl: livekitUrl,
      roomName,
      participantName,
      participantToken,
      agentName: configuredAgentName,
      rate_limit_remaining: rateLimit.remaining,
      ttl_seconds: TOKEN_TTL_SECONDS,
    };

    const headers = new Headers({
      'Cache-Control': 'no-store',
    });
    if (setCookieHeader) {
      headers.append('Set-Cookie', setCookieHeader);
    }

    return NextResponse.json(data, { headers });
  } catch (error) {
    console.error('[/api/token] Failed to create session token:', error);
    return NextResponse.json(
      { error: 'Failed to create session token' },
      {
        status: 500,
        headers: {
          'Cache-Control': 'no-store',
        },
      }
    );
  }
}

function createParticipantToken(
  apiKey: string,
  apiSecret: string,
  userInfo: AccessTokenOptions,
  roomName: string,
  roomConfig: RoomConfiguration
): Promise<string> {
  const at = new AccessToken(apiKey, apiSecret, {
    ...userInfo,
    ttl: TOKEN_TTL,
  });
  const grant: VideoGrant = {
    room: roomName,
    roomJoin: true,
    canPublish: true,
    canPublishData: true,
    canSubscribe: true,
  };
  at.addGrant(grant);
  at.roomConfig = roomConfig;

  return at.toJwt();
}
