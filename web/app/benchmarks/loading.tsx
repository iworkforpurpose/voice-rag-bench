import { KpiRowSkeleton, StateSkeleton } from '@/components/ui/async-states';

export default function Loading() {
  return (
    <main className="mx-auto flex w-full max-w-7xl flex-col gap-6 px-4 py-6 sm:px-6 sm:py-8">
      <StateSkeleton rows={2} label="Loading benchmarks header" />
      <KpiRowSkeleton />
      <StateSkeleton rows={6} label="Loading ablation tables" />
    </main>
  );
}
