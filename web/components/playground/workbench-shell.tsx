'use client';

import { useState } from 'react';
import { SegmentedTabs } from '@/components/ui/segmented-tabs';
import { cn } from '@/lib/shadcn/utils';

type MobilePane = 'call' | 'inspector';

interface WorkbenchShellProps {
  leftPane: React.ReactNode;
  rightPane: React.ReactNode;
  inspectorCount?: number;
  className?: string;
}

export function WorkbenchShell({
  leftPane,
  rightPane,
  inspectorCount,
  className,
}: WorkbenchShellProps) {
  const [mobilePane, setMobilePane] = useState<MobilePane>('call');

  const tabOptions = [
    { id: 'call' as const, label: 'Call' },
    {
      id: 'inspector' as const,
      label: 'Inspector',
      count: inspectorCount && inspectorCount > 0 ? inspectorCount : undefined,
    },
  ];

  return (
    <div className={cn('mx-auto w-full max-w-7xl px-4 py-4 sm:px-6 sm:py-6', className)}>
      <div className="mb-4 lg:hidden">
        <SegmentedTabs
          idPrefix="workbench-mobile"
          label="Workbench panels"
          options={tabOptions}
          value={mobilePane}
          onChange={setMobilePane}
        />
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12 lg:items-start">
        <div
          role="tabpanel"
          aria-labelledby="workbench-mobile-tab-call"
          className={cn('lg:col-span-7', mobilePane === 'call' ? 'block' : 'hidden lg:block')}
        >
          {leftPane}
        </div>

        <aside
          aria-label="Live RAG telemetry and citations"
          role="tabpanel"
          aria-labelledby="workbench-mobile-tab-inspector"
          className={cn(
            'flex flex-col gap-6 lg:col-span-5',
            mobilePane === 'inspector' ? 'flex' : 'hidden lg:flex'
          )}
        >
          {rightPane}
        </aside>
      </div>
    </div>
  );
}
