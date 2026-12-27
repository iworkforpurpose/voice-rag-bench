import { EvalsWorkbench } from '@/components/evals/evals-workbench';
import { getEvalData } from '@/lib/dashboard-data';

export const dynamic = 'force-static';

export default async function EvalsPage() {
  const evalData = await getEvalData();
  return <EvalsWorkbench evalData={evalData} />;
}
