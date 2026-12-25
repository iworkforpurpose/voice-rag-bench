import { NextResponse } from 'next/server';
import {
  AccessToken,
  type AccessTokenOptions,
  RoomAgentDispatch,
  RoomConfiguration,
  type VideoGrant,
} from 'livekit-server-sdk';
import { randomUUID } from 'node:crypto';
import { applyDailyAvatarCap, checkIpRateLimit, extractClientIp } from '@/lib/token-guard';

type ConnectionDetails = {
  serverUrl: string;
  roomName: string;
  participantName: string;
  participantToken: string;
  agentName: string;
  avatar_enabled: boolean;
  avatar_downgraded: boolean;
  avatar_downgrade_reason: string | null;
  avatar_cap_remaining: number;
  rate_limit_remaining: number;
  ttl_seconds: number;
};

const DEFAULT_AGENT_NAME = 'voice-rag-agent';
const TOKEN_TTL = '5m';
const TOKEN_TTL_SECONDS = 300;

export const revalidate = 0;

function parseJsonObject(raw: string | undefined): Record<string, unknown> {
  if (!raw || !raw.trim()) return {};
  try {
    const parsed: unknown = JSON.parse(raw);
    if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
      return parsed as Record<string, unknown>;
    }
  } catch {
    // Ignore malformed metadata JSON and rebuild clean structured metadata below.
  }
  return {};
}

export async function POST(req: Request) {
  const apiKey = process.env.LIVEKIT_API_KEY;
  const apiSecret = process.env.LIVEKIT_API_SECRET;
  const livekitUrl = process.env.LIVEKIT_URL;
  const configuredAgentName = process.env.AGENT_NAME?.trim() || DEFAULT_AGENT_NAME;

  const clientIp = extractClientIp(req);
  const rateLimit = checkIpRateLimit(clientIp);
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

    const metadataFromDispatch = parseJsonObject(requestedAgent?.metadata);
    const metadataFromRoom = parseJsonObject(requestedRoomConfig?.metadata);
    const requestedAvatar =
      typeof body?.avatar_enabled === 'boolean'
        ? body.avatar_enabled
        : metadataFromDispatch.avatar_enabled === true || metadataFromRoom.avatar_enabled === true;

    const avatarDecision = applyDailyAvatarCap(requestedAvatar);
    const effectiveMetadata = JSON.stringify({
      ...metadataFromRoom,
      ...metadataFromDispatch,
      avatar_enabled: avatarDecision.avatarEnabled,
    });

    const roomConfig = new RoomConfiguration({
      metadata: effectiveMetadata,
      agents: [
        new RoomAgentDispatch({
          agentName: configuredAgentName,
          metadata: effectiveMetadata,
        }),
      ],
    });

    const suffix = randomUUID().slice(0, 8);
    const participantName = 'user';
    const participantIdentity = `voice_rag_user_${suffix}`;
    const roomName = `voice_rag_room_${suffix}`;

    const participantToken = await createParticipantToken(
      apiKey,
      apiSecret,
      { identity: participantIdentity, name: participantName },
      roomName,
      roomConfig
    );

    const data: ConnectionDetails = {
      serverUrl: livekitUrl,
      roomName,
      participantName,
      participantToken,
      agentName: configuredAgentName,
      avatar_enabled: avatarDecision.avatarEnabled,
      avatar_downgraded: avatarDecision.avatarDowngraded,
      avatar_downgrade_reason: avatarDecision.downgradeReason,
      avatar_cap_remaining: avatarDecision.remainingToday,
      rate_limit_remaining: rateLimit.remaining,
      ttl_seconds: TOKEN_TTL_SECONDS,
    };

    return NextResponse.json(data, {
      headers: {
        'Cache-Control': 'no-store',
      },
    });
  } catch (error) {
    if (error instanceof Error) {
      console.error(error);
      return NextResponse.json({ error: error.message }, { status: 500 });
    }
    return NextResponse.json({ error: 'Unexpected token generation error' }, { status: 500 });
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
