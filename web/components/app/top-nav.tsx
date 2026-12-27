'use client';

import { useEffect, useRef } from 'react';
import Link from 'next/link';
import { usePathname } from 'next/navigation';
import { Menu } from 'lucide-react';
import { ThemeToggle } from '@/components/app/theme-toggle';
import { cn } from '@/lib/shadcn/utils';

const NAV_ITEMS = [
  { href: '/', label: 'Playground' },
  { href: '/benchmarks', label: 'Benchmarks' },
  { href: '/evals', label: 'Evals' },
] as const;

export function TopNav() {
  const pathname = usePathname();
  const menuRef = useRef<HTMLUListElement>(null);

  useEffect(() => {
    const menuEl = menuRef.current;
    if (!menuEl) return;

    const syncPopoverMode = () => {
      const isDesktop = window.matchMedia('(min-width: 640px)').matches;
      if (isDesktop) {
        menuEl.removeAttribute('popover');
      } else {
        menuEl.setAttribute('popover', 'auto');
      }
    };

    syncPopoverMode();
    const mq = window.matchMedia('(min-width: 640px)');
    mq.addEventListener('change', syncPopoverMode);
    return () => mq.removeEventListener('change', syncPopoverMode);
  }, []);

  const handleLinkClick = () => {
    const menuEl = menuRef.current;
    if (menuEl && menuEl.hasAttribute('popover') && menuEl.matches(':popover-open')) {
      menuEl.hidePopover();
    }
  };

  return (
    <header className="sticky top-0 z-40 w-full border-b border-[var(--hairline)] bg-[var(--surface)]">
      <div className="mx-auto grid h-16 max-w-7xl grid-cols-12 items-center gap-4 px-4 sm:px-6">
        <div className="col-span-6 flex items-center sm:col-span-5">
          <Link
            href="/"
            className="ui-target inline-flex items-center gap-2.5 rounded-sm px-1 font-mono text-sm font-semibold tracking-tight text-[var(--ink)]"
          >
            <span className="size-2 shrink-0 rounded-sm bg-[var(--accent)]" aria-hidden="true" />
            <span>voice-rag-bench</span>
          </Link>
        </div>

        <nav
          aria-label="Primary"
          className="col-span-6 flex items-center justify-end gap-2 sm:col-span-7"
        >
          <ul
            id="primary-nav-menu"
            ref={menuRef}
            className="site-nav-popover rounded-sm border border-[var(--hairline)] bg-[var(--surface)] p-2 sm:border-0 sm:bg-transparent sm:p-0"
          >
            {NAV_ITEMS.map(({ href, label }) => {
              const isCurrent = href === '/' ? pathname === '/' : pathname.startsWith(href);
              return (
                <li key={href}>
                  <Link
                    href={href}
                    onClick={handleLinkClick}
                    aria-current={isCurrent ? 'page' : undefined}
                    className={cn(
                      'site-nav-link ui-target ui-fast-transition flex items-center border-b-2 border-transparent px-3 font-mono text-xs text-[var(--ink-secondary)] hover:text-[var(--ink)]'
                    )}
                  >
                    {label}
                  </Link>
                </li>
              );
            })}
          </ul>

          <ThemeToggle />

          <button
            type="button"
            popoverTarget="primary-nav-menu"
            popoverTargetAction="toggle"
            aria-controls="primary-nav-menu"
            aria-label="Open navigation menu"
            className="site-menu-trigger ui-target ui-fast-transition inline-flex cursor-pointer items-center justify-center rounded-sm border border-[var(--control-border)] bg-[var(--surface)] px-3 font-mono text-xs font-semibold text-[var(--ink)] hover:bg-[var(--surface-inset)] sm:hidden"
          >
            <Menu className="size-4" aria-hidden="true" />
          </button>
        </nav>
      </div>
    </header>
  );
}
