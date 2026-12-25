import { NextResponse } from 'next/server';

export const dynamic = 'force-dynamic';

export async function GET() {
  const agentName = process.env.AGENT_NAME?.trim() || 'voice-rag-agent';
  return NextResponse.json(
    {
      status: 'ok',
      agent_name: agentName,
    },
    {
      headers: {
        'Cache-Control': 'no-store',
      },
    }
  );
}
