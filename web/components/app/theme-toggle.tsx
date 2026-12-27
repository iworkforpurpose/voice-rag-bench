'use client';

import { useEffect, useState } from 'react';
import { useTheme } from 'next-themes';
import { Moon, Sun } from 'lucide-react';
import { cn } from '@/lib/shadcn/utils';

interface ThemeToggleProps {
  className?: string;
}

export function ThemeToggle({ className }: ThemeToggleProps) {
  const { resolvedTheme, setTheme } = useTheme();
  const [mounted, setMounted] = useState(false);

  useEffect(() => {
    setMounted(true);
  }, []);

  const activeTheme = mounted && resolvedTheme === 'dark' ? 'dark' : 'light';
  const nextTheme = activeTheme === 'dark' ? 'light' : 'dark';

  useEffect(() => {
    if (!mounted) return;
    const meta = document.querySelector<HTMLMetaElement>('meta[name="color-scheme"]');
    if (meta) {
      meta.content = activeTheme;
    }
  }, [activeTheme, mounted]);

  return (
    <button
      type="button"
      onClick={() => setTheme(nextTheme)}
      aria-label={`Switch to ${nextTheme} theme`}
      aria-pressed={activeTheme === 'dark'}
      className={cn(
        'ui-target ui-fast-transition inline-flex cursor-pointer items-center justify-center gap-2 rounded-sm border border-[var(--control-border)] bg-[var(--surface)] px-3 font-mono text-xs font-semibold text-[var(--ink)] hover:bg-[var(--surface-inset)]',
        className
      )}
    >
      <span className="relative inline-flex size-4 items-center justify-center" aria-hidden="true">
        <Sun
          className="ui-icon-morph absolute size-4"
          data-state={activeTheme === 'light' ? 'visible' : 'hidden'}
        />
        <Moon
          className="ui-icon-morph absolute size-4"
          data-state={activeTheme === 'dark' ? 'visible' : 'hidden'}
        />
      </span>
      <span className="hidden sm:inline">{activeTheme === 'dark' ? 'Dark' : 'Light'}</span>
    </button>
  );
}
