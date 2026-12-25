'use client';

import { useEffect, useRef } from 'react';
import Link from 'next/link';
import { usePathname } from 'next/navigation';
import { Activity, BarChart3, CheckCircle2, Menu, Mic } from 'lucide-react';
import { ThemeToggle } from '@/components/app/theme-toggle';
import { cn } from '@/lib/shadcn/utils';

const NAV_ITEMS = [
  { href: '/', label: 'Playground', icon: Mic },
  { href: '/benchmarks', label: 'Benchmarks', icon: BarChart3 },
  { href: '/evals', label: 'Evals', icon: CheckCircle2 },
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
    <header className="border-border/80 bg-background/90 sticky top-0 z-40 w-full border-b backdrop-blur-md">
      <div className="mx-auto flex h-14 max-w-7xl items-center justify-between gap-4 px-4 sm:px-6">
        <div className="flex items-center gap-3">
          <Link
            href="/"
            className="focus-visible:ring-ring flex items-center gap-2.5 rounded-md px-1 py-1 focus-visible:ring-2 focus-visible:outline-none"
          >
            <span className="border-primary/40 bg-primary/10 text-primary flex size-7 items-center justify-center rounded-md border">
              <Activity className="size-4" aria-hidden="true" />
            </span>
            <span className="flex flex-col leading-none">
              <span className="font-mono text-xs font-bold tracking-wider uppercase">
                voice-rag-bench
              </span>
              <span className="text-muted-foreground hidden font-mono text-[10px] sm:inline">
                LiveKit · Pipecat · Bilingual RAG
              </span>
            </span>
          </Link>
        </div>

        <nav aria-label="Primary" className="flex items-center gap-2">
          <button
            type="button"
            popoverTarget="primary-nav-menu"
            popoverTargetAction="toggle"
            aria-controls="primary-nav-menu"
            className="site-menu-trigger border-border bg-card text-foreground hover:bg-accent focus-visible:ring-ring inline-flex h-9 items-center gap-1.5 rounded-md border px-3 font-mono text-xs font-medium focus-visible:ring-2 focus-visible:outline-none sm:hidden"
          >
            <Menu className="size-4" aria-hidden="true" />
            <span>Menu</span>
          </button>

          <ul
            id="primary-nav-menu"
            ref={menuRef}
            className="site-nav-popover border-border bg-popover text-popover-foreground rounded-lg border p-2 shadow-lg sm:border-0 sm:bg-transparent sm:p-0 sm:shadow-none"
          >
            {NAV_ITEMS.map(({ href, label, icon: Icon }) => {
              const isCurrent = href === '/' ? pathname === '/' : pathname.startsWith(href);
              return (
                <li key={href}>
                  <Link
                    href={href}
                    onClick={handleLinkClick}
                    aria-current={isCurrent ? 'page' : undefined}
                    className={cn(
                      'site-nav-link text-muted-foreground hover:bg-accent/70 hover:text-foreground focus-visible:ring-ring flex items-center gap-2 rounded-md border border-transparent px-3 py-1.5 font-mono text-xs font-medium transition-colors focus-visible:ring-2 focus-visible:outline-none',
                      isCurrent && 'font-semibold'
                    )}
                  >
                    <Icon className="size-3.5 shrink-0" aria-hidden="true" />
                    <span>{label}</span>
                  </Link>
                </li>
              );
            })}
          </ul>

          <div className="border-border/70 hidden border-l pl-2 sm:block">
            <ThemeToggle className="w-auto" />
          </div>
        </nav>
      </div>
    </header>
  );
}
