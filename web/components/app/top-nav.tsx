'use client';

import { useEffect, useRef } from 'react';
import Link from 'next/link';
import { usePathname } from 'next/navigation';
import { Menu } from 'lucide-react';
import { LiveUsageCapsule } from '@/components/app/live-usage-capsule';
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
      <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-x-4 gap-y-2 px-4 py-2.5 sm:px-6 md:h-16 md:flex-nowrap md:py-0">
        <Link
          href="/"
          className="ui-target order-1 inline-flex shrink-0 items-center gap-2.5 rounded-sm px-1 font-mono text-sm font-semibold tracking-tight text-[var(--ink)]"
        >
          <span className="size-2 shrink-0 rounded-sm bg-[var(--accent)]" aria-hidden="true" />
          <span>voice-rag-bench</span>
        </Link>

        <div className="order-3 flex w-full items-center justify-between border-t border-[var(--hairline)] pt-2 md:order-2 md:mr-auto md:w-auto md:border-t-0 md:pt-0">
          <span className="font-mono text-xs text-[var(--ink-muted)] md:hidden">
            Voice activity
          </span>
          <LiveUsageCapsule />
        </div>

        <nav
          aria-label="Primary"
          className="order-2 flex items-center justify-end gap-2 md:order-3"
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
