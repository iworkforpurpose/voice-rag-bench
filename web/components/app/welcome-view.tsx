'use client';

import { useState } from 'react';
import { Check, Copy, Mic, ShieldAlert, Sparkles, Video, Volume2 } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { SAMPLE_PROMPTS, type SamplePrompt } from '@/lib/playground-types';
import { cn } from '@/lib/shadcn/utils';

interface WelcomeViewProps {
  avatarEnabled: boolean;
  onAvatarEnabledChange: (enabled: boolean) => void;
  selectedPrompt: SamplePrompt | null;
  onSelectPrompt: (prompt: SamplePrompt | null) => void;
  startError: string | null;
  isStarting: boolean;
  onStartCall: () => void;
}

export function WelcomeView({
  avatarEnabled,
  onAvatarEnabledChange,
  selectedPrompt,
  onSelectPrompt,
  startError,
  isStarting,
  onStartCall,
  ref,
  className,
  ...props
}: React.ComponentProps<'div'> & WelcomeViewProps) {
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const handleChipClick = async (prompt: SamplePrompt) => {
    const next = selectedPrompt?.id === prompt.id ? null : prompt;
    onSelectPrompt(next);
    if (next && typeof navigator !== 'undefined' && navigator.clipboard) {
      try {
        await navigator.clipboard.writeText(prompt.query);
        setCopiedId(prompt.id);
        setTimeout(() => {
          setCopiedId((prev) => (prev === prompt.id ? null : prev));
        }, 1800);
      } catch {
        // Ignore clipboard errors in restricted contexts.
      }
    }
  };

  return (
    <div
      ref={ref}
      className={cn('mx-auto flex w-full max-w-4xl flex-col gap-6 px-4 py-8 sm:px-6', className)}
      {...props}
    >
      {/* Hero Header */}
      <section className="border-border bg-card rounded-2xl border p-6 shadow-sm sm:p-8">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <span className="border-primary/30 bg-primary/10 text-primary inline-flex items-center gap-1.5 rounded-full border px-3 py-1 font-mono text-[11px] font-medium">
            <Sparkles className="size-3.5" aria-hidden="true" />
            Pacific Crest University · Bilingual Admissions RAG
          </span>
          <span className="text-muted-foreground font-mono text-[11px]">
            EN / HI / Hinglish · Hybrid Dense + BM25 RRF
          </span>
        </div>

        <h1 className="mt-4 text-2xl font-semibold tracking-tight sm:text-3xl">
          Live Voice &amp; Avatar RAG Playground
        </h1>
        <p className="text-muted-foreground mt-2 max-w-2xl text-sm leading-relaxed">
          Speak in English, Hindi, or Hinglish—or click a sample prompt below. Grounded source
          citations (<code className="text-foreground font-mono text-xs">rag.citations</code>),
          per-hop turn latency &amp; cost (
          <code className="text-foreground font-mono text-xs">rag.telemetry</code>), and avatar
          status (<code className="text-foreground font-mono text-xs">rag.status</code>) stream live
          over WebRTC DataChannels.
        </p>

        {/* Pre-Call Mode Toggle */}
        <div className="mt-6">
          <p
            id="modality-toggle-label"
            className="text-muted-foreground mb-2.5 font-mono text-[11px] font-semibold tracking-wider uppercase"
          >
            Session Modality
          </p>
          <div
            role="radiogroup"
            aria-labelledby="modality-toggle-label"
            className="grid gap-3 sm:grid-cols-2"
          >
            <button
              type="button"
              role="radio"
              aria-checked={!avatarEnabled}
              onClick={() => onAvatarEnabledChange(false)}
              className={cn(
                'focus-visible:ring-ring flex cursor-pointer items-start gap-3 rounded-xl border p-4 text-left transition-all focus-visible:ring-2 focus-visible:outline-none',
                !avatarEnabled
                  ? 'border-primary bg-primary/10 shadow-xs'
                  : 'border-border bg-background/50 hover:border-border/90 hover:bg-muted/40'
              )}
            >
              <span
                className={cn(
                  'mt-0.5 flex size-9 shrink-0 items-center justify-center rounded-lg border',
                  !avatarEnabled
                    ? 'border-primary/40 bg-primary/15 text-primary'
                    : 'border-border bg-muted text-muted-foreground'
                )}
              >
                <Volume2 className="size-4" aria-hidden="true" />
              </span>
              <span className="min-w-0 flex-1">
                <span className="flex items-center justify-between gap-2">
                  <span className="text-sm font-semibold">Voice-Only (Default)</span>
                  <span className="rounded border border-emerald-500/30 bg-emerald-500/10 px-1.5 py-0.5 font-mono text-[10px] text-emerald-300">
                    $0.088/min
                  </span>
                </span>
                <span className="text-muted-foreground mt-1 block text-xs leading-relaxed">
                  Lowest latency (~715 ms p50 / ~857 ms p95) using Deepgram Nova-3 + Gemini Flash +
                  ElevenLabs Flash v2.5.
                </span>
              </span>
            </button>

            <button
              type="button"
              role="radio"
              aria-checked={avatarEnabled}
              onClick={() => onAvatarEnabledChange(true)}
              className={cn(
                'focus-visible:ring-ring flex cursor-pointer items-start gap-3 rounded-xl border p-4 text-left transition-all focus-visible:ring-2 focus-visible:outline-none',
                avatarEnabled
                  ? 'border-primary bg-primary/10 shadow-xs'
                  : 'border-border bg-background/50 hover:border-border/90 hover:bg-muted/40'
              )}
            >
              <span
                className={cn(
                  'mt-0.5 flex size-9 shrink-0 items-center justify-center rounded-lg border',
                  avatarEnabled
                    ? 'border-primary/40 bg-primary/15 text-primary'
                    : 'border-border bg-muted text-muted-foreground'
                )}
              >
                <Video className="size-4" aria-hidden="true" />
              </span>
              <span className="min-w-0 flex-1">
                <span className="flex items-center justify-between gap-2">
                  <span className="text-sm font-semibold">Tavus Avatar (90s Cap)</span>
                  <span className="rounded border border-amber-500/30 bg-amber-500/10 px-1.5 py-0.5 font-mono text-[10px] text-amber-300">
                    $0.438/min
                  </span>
                </span>
                <span className="text-muted-foreground mt-1 block text-xs leading-relaxed">
                  Opt-in Tavus CVI lip-sync (+96 ms p50). Automatically stops video at 90s or falls
                  back seamlessly to Voice-Only.
                </span>
              </span>
            </button>
          </div>
        </div>

        {/* Sample Bilingual Prompts */}
        <div className="mt-6">
          <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
            <p className="text-muted-foreground font-mono text-[11px] font-semibold tracking-wider uppercase">
              Sample Bilingual Prompts (Click to Queue &amp; Copy)
            </p>
            {selectedPrompt && (
              <button
                type="button"
                onClick={() => onSelectPrompt(null)}
                className="text-muted-foreground hover:text-foreground font-mono text-[11px] underline underline-offset-4"
              >
                Clear queued prompt
              </button>
            )}
          </div>

          <div className="grid gap-2.5 md:grid-cols-3">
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
                    'focus-visible:ring-ring flex cursor-pointer flex-col justify-between rounded-xl border p-3.5 text-left transition-all focus-visible:ring-2 focus-visible:outline-none',
                    isSelected
                      ? 'border-primary bg-primary/10'
                      : 'border-border bg-background/60 hover:border-primary/40 hover:bg-muted/40'
                  )}
                >
                  <div>
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-primary font-mono text-[10px] font-semibold tracking-wide uppercase">
                        {prompt.tag}
                      </span>
                      {isCopied ? (
                        <Check className="size-3.5 text-emerald-400" aria-hidden="true" />
                      ) : (
                        <Copy className="text-muted-foreground size-3.5" aria-hidden="true" />
                      )}
                    </div>
                    <p className="mt-1 text-xs font-semibold">{prompt.label}</p>
                    <p className="text-muted-foreground mt-1 text-xs leading-relaxed">
                      &ldquo;{prompt.query}&rdquo;
                    </p>
                  </div>
                  {isSelected && (
                    <span className="text-primary mt-2 font-mono text-[10px] font-medium">
                      Queued — will send automatically on connect
                    </span>
                  )}
                </button>
              );
            })}
          </div>
        </div>

        {/* Error Alert if token endpoint returned 429 or failure */}
        {startError && (
          <div
            role="alert"
            className="border-destructive/40 bg-destructive/10 text-destructive mt-5 flex items-start gap-2.5 rounded-lg border px-3.5 py-2.5 text-xs"
          >
            <ShieldAlert className="mt-0.5 size-4 shrink-0" aria-hidden="true" />
            <span>{startError}</span>
          </div>
        )}

        {/* Start Call Action */}
        <div className="mt-6 flex flex-wrap items-center justify-between gap-4 border-t pt-5">
          <div className="text-muted-foreground font-mono text-[11px]">
            <span>3-min session cap · 5-min short-lived JWT · Explicit agent dispatch</span>
          </div>
          <Button
            size="lg"
            disabled={isStarting}
            onClick={onStartCall}
            className="min-w-56 cursor-pointer rounded-full font-mono text-xs font-bold tracking-wider uppercase"
          >
            <Mic className="size-4" aria-hidden="true" />
            {isStarting
              ? 'Connecting...'
              : avatarEnabled
                ? 'Start Avatar Call (90s Cap)'
                : 'Start Voice Call'}
          </Button>
        </div>
      </section>
    </div>
  );
}
