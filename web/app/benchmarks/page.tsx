import { BenchmarksWorkbench } from '@/components/benchmarks/benchmarks-workbench';
import { getBenchmarksData } from '@/lib/dashboard-data';

export const dynamic = 'force-static';

export default async function BenchmarksPage() {
  const data = await getBenchmarksData();
  return <BenchmarksWorkbench data={data} />;
}
