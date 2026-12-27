'use client';

import { useEffect, useRef, useState } from 'react';
import { Check, Copy, Mic } from 'lucide-react';
import { ErrorBanner } from '@/components/ui/async-states';
import { Button } from '@/components/ui/button';
import { copyTextSafely } from '@/lib/playground-session-helpers';
import { SAMPLE_PROMPTS, type SamplePrompt } from '@/lib/playground-types';
import { cn } from '@/lib/shadcn/utils';

interface WelcomeViewProps {
  selectedPrompt: SamplePrompt | null;
  onSelectPrompt: (prompt: SamplePrompt | null) => void;
  startError: string | null;
  isStarting: boolean;
  onStartCall: () => void;
}

export function WelcomeView({
  selectedPrompt,
  onSelectPrompt,
  startError,
  isStarting,
  onStartCall,
  ref,
  className,
  ...props
}: React.ComponentProps<'section'> & WelcomeViewProps) {
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const copyTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) {
        clearTimeout(copyTimerRef.current);
      }
    };
  }, []);

  const handleChipClick = async (prompt: SamplePrompt) => {
    const next = selectedPrompt?.id === prompt.id ? null : prompt;
    onSelectPrompt(next);
    if (!next) return;
    const copied = await copyTextSafely(prompt.query);
    if (copied) {
      setCopiedId(prompt.id);
      if (copyTimerRef.current !== null) {
        clearTimeout(copyTimerRef.current);
      }
      copyTimerRef.current = setTimeout(() => {
        setCopiedId((prev) => (prev === prompt.id ? null : prev));
      }, 1200);
    }
  };

  return (
    <section
      ref={ref}
      aria-labelledby="workbench-heading"
      className={cn('rounded-sm border border-[var(--hairline)] bg-[var(--surface)]', className)}
      {...props}
    >
      <div className="border-b border-[var(--hairline)] px-4 py-6 sm:px-6">
        <p className="font-mono text-xs text-[var(--ink-muted)]">
          Pacific Crest University · EN / HI / Hinglish · Dense + BM25 RRF
        </p>
        <h1
          id="workbench-heading"
          className="mt-2 text-2xl font-semibold tracking-tight text-[var(--ink)]"
        >
          Live Voice RAG Workbench
        </h1>
        <p className="mt-2 text-sm leading-relaxed text-[var(--ink-secondary)]">
          Speak in English, Hindi, or Hinglish, or stage a sample query below. Grounded citations (
          <code className="font-mono text-xs text-[var(--ink)]">rag.citations</code>) and per-hop
          latency (<code className="font-mono text-xs text-[var(--ink)]">rag.telemetry</code>)
          stream over WebRTC DataChannels.
        </p>
      </div>

      <div className="px-4 py-6 sm:px-6">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="font-mono text-xs font-semibold text-[var(--ink-muted)] uppercase">
            Sample Bilingual Prompts (Click to Queue &amp; Copy)
          </h2>
          {selectedPrompt && (
            <Button type="button" variant="ghost" size="sm" onClick={() => onSelectPrompt(null)}>
              Clear queued prompt
            </Button>
          )}
        </div>

        <div className="mt-3 divide-y divide-[var(--hairline)] rounded-sm border border-[var(--hairline)]">
          {SAMPLE_PROMPTS.map((prompt) => {
            const isSelected = selectedPrompt?.id === prompt.id;
            const isCopied = copiedId === prompt.id;
            return (
              <button
                key={prompt.id}
                type="button"
                onClick={() => void handleChipClick(prompt)}
                aria-pressed={isSelected}
                className={cn(
                  'ui-target ui-fast-transition flex w-full cursor-pointer flex-col gap-2 px-4 py-3.5 text-left',
                  isSelected
                    ? 'border-l-2 border-l-[var(--accent)] bg-[var(--accent-subtle)]'
                    : 'bg-[var(--surface)] hover:bg-[var(--surface-inset)]'
                )}
              >
                <div className="flex w-full items-start justify-between gap-3">
                  <div className="flex min-w-0 flex-1 flex-col gap-0.5 sm:flex-row sm:items-center sm:justify-between sm:gap-3">
                    <span className="font-mono text-xs font-semibold text-[var(--ink)]">
                      {prompt.label}
                    </span>
                    <span className="font-mono text-xs text-[var(--ink-muted)]">{prompt.tag}</span>
                  </div>

                  <span className="inline-flex shrink-0 items-center gap-1.5 font-mono text-xs text-[var(--ink-muted)]">
                    {isCopied && <span>Copied</span>}
                    <span
                      className="relative inline-flex size-4 items-center justify-center"
                      aria-hidden="true"
                    >
                      <Copy
                        className="ui-icon-morph absolute size-3.5"
                        data-state={isCopied ? 'hidden' : 'visible'}
                      />
                      <Check
                        className="ui-icon-morph absolute size-3.5 text-[var(--status-ok)]"
                        data-state={isCopied ? 'visible' : 'hidden'}
                      />
                    </span>
                  </span>
                </div>

                <p className="text-sm leading-relaxed text-[var(--ink-secondary)]">
                  &ldquo;{prompt.query}&rdquo;
                </p>

                {isSelected && (
                  <span className="font-mono text-xs font-semibold text-[var(--accent)]">
                    Queued to send automatically on connect
                  </span>
                )}
              </button>
            );
          })}
        </div>

        {startError && <ErrorBanner className="mt-4" message={startError} />}
      </div>

      <div className="flex flex-wrap items-center justify-between gap-4 border-t border-[var(--hairline)] bg-[var(--surface-inset)] px-4 py-4 sm:px-6">
        <p className="font-mono text-xs text-[var(--ink-muted)]">
          3-min session cap · 5-min short-lived JWT · Explicit agent dispatch
        </p>
        <Button
          type="button"
          variant="primary"
          size="lg"
          isPending={isStarting}
          onClick={onStartCall}
          className="w-full sm:w-auto"
        >
          {!isStarting && <Mic className="size-4" aria-hidden="true" />}
          <span>{isStarting ? 'Connecting...' : 'Start Voice Call'}</span>
        </Button>
      </div>
    </section>
  );
}
