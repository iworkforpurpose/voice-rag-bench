import * as React from 'react';
import { type VariantProps, cva } from 'class-variance-authority';
import { Loader2 } from 'lucide-react';
import { Slot } from 'radix-ui';
import { cn } from '@/lib/shadcn/utils';

const buttonVariants = cva(
  'ui-target ui-fast-transition inline-flex shrink-0 cursor-pointer items-center justify-center gap-2 rounded-sm font-mono text-xs font-semibold whitespace-nowrap disabled:pointer-events-none disabled:cursor-not-allowed disabled:opacity-45 [&_svg]:pointer-events-none [&_svg]:size-4 [&_svg]:shrink-0',
  {
    variants: {
      variant: {
        primary:
          'border border-[var(--accent)] bg-[var(--accent)] text-[var(--accent-ink)] hover:border-[var(--accent-hover)] hover:bg-[var(--accent-hover)]',
        default:
          'border border-[var(--accent)] bg-[var(--accent)] text-[var(--accent-ink)] hover:border-[var(--accent-hover)] hover:bg-[var(--accent-hover)]',
        outline:
          'border border-[var(--control-border)] bg-[var(--surface)] text-[var(--ink)] hover:bg-[var(--surface-inset)]',
        secondary:
          'border border-[var(--hairline)] bg-[var(--surface-inset)] text-[var(--ink)] hover:border-[var(--control-border)]',
        ghost:
          'border border-transparent bg-transparent text-[var(--ink-secondary)] hover:bg-[var(--surface-inset)] hover:text-[var(--ink)]',
        destructive:
          'border border-[var(--status-fail)] bg-[var(--status-fail-bg)] text-[var(--status-fail)] hover:opacity-90',
        link: 'border-0 bg-transparent text-[var(--accent)] underline-offset-4 hover:underline',
      },
      size: {
        default: 'h-10 px-4',
        sm: 'h-10 px-3',
        lg: 'h-11 px-5',
        icon: 'size-10 p-0',
      },
    },
    defaultVariants: {
      variant: 'outline',
      size: 'default',
    },
  }
);

export interface ButtonProps
  extends React.ComponentProps<'button'>,
    VariantProps<typeof buttonVariants> {
  asChild?: boolean;
  isPending?: boolean;
}

export function Button({
  className,
  variant = 'outline',
  size = 'default',
  asChild = false,
  isPending = false,
  disabled,
  children,
  ...props
}: ButtonProps) {
  const Comp = asChild ? Slot.Root : 'button';

  return (
    <Comp
      data-slot="button"
      data-variant={variant}
      data-size={size}
      disabled={disabled || isPending}
      aria-busy={isPending || undefined}
      className={cn(buttonVariants({ variant, size, className }))}
      {...props}
    >
      {isPending && <Loader2 className="size-4 animate-spin" aria-hidden="true" />}
      {children}
    </Comp>
  );
}

export { buttonVariants };
