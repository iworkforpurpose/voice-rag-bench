import * as React from 'react';
import { AlertTriangle } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { cn } from '@/lib/shadcn/utils';

export function StateSkeleton({
  rows = 4,
  label = 'Loading view',
  className,
}: {
  rows?: number;
  label?: string;
  className?: string;
}) {
  return (
    <div
      role="status"
      aria-busy="true"
      aria-label={label}
      className={cn(
        'divide-y divide-[var(--hairline)] border border-[var(--hairline)] bg-[var(--surface)]',
        className
      )}
    >
      {Array.from({ length: rows }).map((_, idx) => (
        <div key={idx} className="flex items-center justify-between gap-4 px-4 py-4">
          <div className="ui-pulse-reduced h-4 w-2/5 animate-pulse rounded-sm bg-[var(--surface-inset)]" />
          <div className="ui-pulse-reduced h-4 w-1/4 animate-pulse rounded-sm bg-[var(--surface-inset)]" />
        </div>
      ))}
    </div>
  );
}

export function KpiRowSkeleton() {
  return (
    <div
      role="status"
      aria-busy="true"
      aria-label="Loading key metrics"
      className="grid grid-cols-1 divide-y divide-[var(--hairline)] rounded-sm border border-[var(--hairline)] bg-[var(--surface)] sm:grid-cols-2 sm:divide-y-0 lg:grid-cols-4 lg:divide-x"
    >
      {Array.from({ length: 4 }).map((_, idx) => (
        <div key={idx} className="flex flex-col gap-2 p-4 sm:p-5">
          <div className="ui-pulse-reduced h-3 w-24 animate-pulse rounded-sm bg-[var(--surface-inset)]" />
          <div className="ui-pulse-reduced h-7 w-28 animate-pulse rounded-sm bg-[var(--surface-inset)]" />
          <div className="ui-pulse-reduced h-3 w-36 animate-pulse rounded-sm bg-[var(--surface-inset)]" />
        </div>
      ))}
    </div>
  );
}

export function EmptyState({
  title,
  description,
  actionLabel,
  onAction,
  className,
}: {
  title: string;
  description: string;
  actionLabel?: string;
  onAction?: () => void;
  className?: string;
}) {
  return (
    <div
      className={cn(
        'flex flex-col items-start justify-between gap-4 rounded-sm border border-[var(--hairline)] bg-[var(--surface)] p-6 sm:flex-row sm:items-center',
        className
      )}
    >
      <div className="flex flex-col gap-1">
        <p className="font-mono text-sm font-semibold text-[var(--ink)]">{title}</p>
        <p className="text-xs leading-relaxed text-[var(--ink-secondary)]">{description}</p>
      </div>
      {actionLabel && onAction && (
        <Button type="button" variant="outline" onClick={onAction}>
          {actionLabel}
        </Button>
      )}
    </div>
  );
}

export function ErrorBanner({
  message,
  actionLabel,
  onAction,
  className,
}: {
  message: string;
  actionLabel?: string;
  onAction?: () => void;
  className?: string;
}) {
  return (
    <div
      role="alert"
      className={cn(
        'flex flex-wrap items-center justify-between gap-3 rounded-sm border border-[var(--status-fail)] bg-[var(--status-fail-bg)] px-4 py-3 text-[var(--status-fail)]',
        className
      )}
    >
      <div className="flex items-start gap-2.5">
        <AlertTriangle className="mt-0.5 size-4 shrink-0" aria-hidden="true" />
        <p className="text-xs leading-relaxed font-semibold">{message}</p>
      </div>
      {actionLabel && onAction && (
        <Button type="button" variant="outline" size="sm" onClick={onAction}>
          {actionLabel}
        </Button>
      )}
    </div>
  );
}

export interface KpiCell {
  id: string;
  label: string;
  value: string;
  detail: string;
  accent?: boolean;
}

export function KpiStrip({
  label,
  items,
  className,
}: {
  label: string;
  items: readonly KpiCell[];
  className?: string;
}) {
  const capped = items.slice(0, 4);

  return (
    <section
      aria-label={label}
      className={cn(
        'grid grid-cols-1 divide-y divide-[var(--hairline)] rounded-sm border border-[var(--hairline)] bg-[var(--surface)] sm:grid-cols-2 lg:grid-cols-4 lg:divide-x lg:divide-y-0',
        className
      )}
    >
      {capped.map((item, idx) => (
        <div
          key={item.id}
          className={cn(
            'flex flex-col justify-between gap-2 p-4 sm:p-5',
            idx % 2 === 1 && 'sm:border-l sm:border-[var(--hairline)] lg:border-l-0',
            idx >= 2 && 'sm:border-t sm:border-[var(--hairline)] lg:border-t-0'
          )}
        >
          <p className="font-mono text-xs text-[var(--ink-muted)] uppercase">{item.label}</p>
          <p
            className={cn(
              'font-mono text-2xl font-semibold tabular-nums',
              item.accent ? 'text-[var(--accent)]' : 'text-[var(--ink)]'
            )}
          >
            {item.value}
          </p>
          <p className="text-xs text-[var(--ink-secondary)]">{item.detail}</p>
        </div>
      ))}
    </section>
  );
}
