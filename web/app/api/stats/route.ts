import { NextResponse } from 'next/server';
import { getUsageStats } from '@/lib/usage-stats';

export const dynamic = 'force-dynamic';
export const revalidate = 0;

export async function GET() {
  const payload = await getUsageStats();
  return NextResponse.json(payload, {
    headers: {
      'Cache-Control': 'no-store',
    },
  });
}
