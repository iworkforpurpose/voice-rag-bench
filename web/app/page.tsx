import { App } from '@/components/app/app';

export const dynamic = 'force-dynamic';

export default function Page() {
  const hasLocalTokenConfig = Boolean(
    process.env.LIVEKIT_URL && process.env.LIVEKIT_API_KEY && process.env.LIVEKIT_API_SECRET
  );
  const tokenServerId = hasLocalTokenConfig ? undefined : process.env.LIVEKIT_TOKEN_SERVER_ID;
  const isHomepageAgent = !hasLocalTokenConfig && !tokenServerId;
  const tokenEndpoint = isHomepageAgent
    ? 'https://livekit.com/api/homepage-agent/token'
    : '/api/token';
  const agentName = process.env.AGENT_NAME?.trim() || 'voice-rag-agent';

  return (
    <App
      tokenServerId={tokenServerId}
      tokenEndpoint={tokenEndpoint}
      agentName={agentName}
      isVideoInputSupported={false}
    />
  );
}
