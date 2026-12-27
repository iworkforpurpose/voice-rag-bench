'use client';

import * as React from 'react';
import { cn } from '@/lib/shadcn/utils';

export interface TabOption<T extends string> {
  id: T;
  label: string;
  count?: number;
}

interface SegmentedTabsProps<T extends string> {
  label: string;
  options: readonly TabOption<T>[];
  value: T;
  onChange: (next: T) => void;
  idPrefix: string;
  className?: string;
}

export function SegmentedTabs<T extends string>({
  label,
  options,
  value,
  onChange,
  idPrefix,
  className,
}: SegmentedTabsProps<T>) {
  const buttonRefs = React.useRef<Array<HTMLButtonElement | null>>([]);

  const handleKeyDown = (idx: number, e: React.KeyboardEvent<HTMLButtonElement>) => {
    let nextIdx: number | null = null;
    if (e.key === 'ArrowRight') nextIdx = (idx + 1) % options.length;
    else if (e.key === 'ArrowLeft') nextIdx = (idx - 1 + options.length) % options.length;
    else if (e.key === 'Home') nextIdx = 0;
    else if (e.key === 'End') nextIdx = options.length - 1;

    if (nextIdx !== null) {
      e.preventDefault();
      const target = options[nextIdx];
      if (target) {
        onChange(target.id);
        buttonRefs.current[nextIdx]?.focus();
      }
    }
  };

  return (
    <div
      role="tablist"
      aria-label={label}
      className={cn(
        'flex w-full overflow-x-auto border-b border-[var(--hairline)] bg-[var(--surface)]',
        className
      )}
    >
      {options.map((opt, idx) => {
        const selected = opt.id === value;
        return (
          <button
            key={opt.id}
            ref={(el) => {
              buttonRefs.current[idx] = el;
            }}
            id={`${idPrefix}-tab-${opt.id}`}
            type="button"
            role="tab"
            aria-selected={selected}
            tabIndex={selected ? 0 : -1}
            onClick={() => onChange(opt.id)}
            onKeyDown={(e) => handleKeyDown(idx, e)}
            className={cn(
              'ui-target ui-fast-transition relative shrink-0 cursor-pointer border-b-2 px-4 font-mono text-xs whitespace-nowrap',
              selected
                ? 'border-[var(--accent)] bg-[var(--surface-inset)] font-semibold text-[var(--ink)]'
                : 'border-transparent text-[var(--ink-secondary)] hover:bg-[var(--surface-inset)] hover:text-[var(--ink)]'
            )}
          >
            <span>{opt.label}</span>
            {opt.count !== undefined && (
              <span className="ml-2 text-[var(--ink-muted)] tabular-nums">({opt.count})</span>
            )}
          </button>
        );
      })}
    </div>
  );
}
