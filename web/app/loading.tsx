import { StateSkeleton } from '@/components/ui/async-states';

export default function Loading() {
  return (
    <main className="mx-auto grid w-full max-w-7xl grid-cols-1 gap-6 px-4 py-6 sm:px-6 lg:grid-cols-12">
      <div className="lg:col-span-7">
        <StateSkeleton rows={5} label="Loading voice workbench" />
      </div>
      <div className="flex flex-col gap-6 lg:col-span-5">
        <StateSkeleton rows={3} label="Loading latency HUD" />
        <StateSkeleton rows={3} label="Loading citations panel" />
      </div>
    </main>
  );
}
