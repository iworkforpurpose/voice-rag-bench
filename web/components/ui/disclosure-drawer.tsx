'use client';

import * as React from 'react';
import { X } from 'lucide-react';
import { Button } from '@/components/ui/button';

interface DisclosureDrawerProps {
  open: boolean;
  title: string;
  subtitle?: string;
  onClose: () => void;
  children: React.ReactNode;
}

export function DisclosureDrawer({
  open,
  title,
  subtitle,
  onClose,
  children,
}: DisclosureDrawerProps) {
  const dialogRef = React.useRef<HTMLDialogElement>(null);
  const titleId = React.useId();

  React.useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    if (open && !dialog.open) {
      dialog.showModal();
    } else if (!open && dialog.open) {
      dialog.close();
    }
  }, [open]);

  const handleBackdropClick = (e: React.MouseEvent<HTMLDialogElement>) => {
    if (e.target === dialogRef.current) {
      onClose();
    }
  };

  return (
    <dialog
      ref={dialogRef}
      aria-labelledby={titleId}
      onClose={onClose}
      onClick={handleBackdropClick}
      className="ui-drawer-dialog"
    >
      <div className="flex h-full flex-col bg-[var(--surface)]">
        <div className="flex items-start justify-between gap-4 border-b border-[var(--hairline)] px-4 py-4 sm:px-6">
          <div className="min-w-0 flex-1">
            <h2 id={titleId} className="font-mono text-sm font-semibold text-[var(--ink)]">
              {title}
            </h2>
            {subtitle && <p className="mt-1 text-xs text-[var(--ink-secondary)]">{subtitle}</p>}
          </div>
          <Button type="button" variant="outline" size="icon" onClick={onClose} aria-label="Close">
            <X className="size-4" aria-hidden="true" />
          </Button>
        </div>

        <div className="flex-1 overflow-y-auto px-4 py-5 sm:px-6">{children}</div>
      </div>
    </dialog>
  );
}
