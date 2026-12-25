'use client';

import { AlertTriangle, Archive, BookOpen, ExternalLink, FileText } from 'lucide-react';
import type { CitationsPayload } from '@/lib/playground-types';
import { cn } from '@/lib/shadcn/utils';

interface CitationsPanelProps {
  latestCitations: CitationsPayload | null;
}

function isHttpUrl(url: string): boolean {
  return url.startsWith('https://') || url.startsWith('http://');
}

export function CitationsPanel({ latestCitations }: CitationsPanelProps) {
  return (
    <section
      aria-labelledby="citations-panel-heading"
      className="border-border bg-card flex min-h-[260px] flex-col rounded-xl border"
    >
      <div className="border-border/80 flex flex-wrap items-center justify-between gap-2 border-b px-4 py-3">
        <div className="flex items-center gap-2">
          <BookOpen className="text-primary size-4" aria-hidden="true" />
          <h2
            id="citations-panel-heading"
            className="font-mono text-xs font-semibold tracking-wider uppercase"
          >
            Source Citations
          </h2>
          <span className="border-border bg-muted text-muted-foreground rounded px-1.5 py-0.5 font-mono text-[10px]">
            rag.citations
          </span>
        </div>

        {latestCitations && (
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="border-border bg-secondary text-secondary-foreground rounded px-2 py-0.5 font-mono text-[11px]">
              {latestCitations.citations.length} docs · {latestCitations.latency_ms.toFixed(1)} ms
            </span>
            {latestCitations.include_archived && (
              <span className="inline-flex items-center gap-1 rounded border border-amber-500/30 bg-amber-500/10 px-2 py-0.5 font-mono text-[11px] text-amber-300">
                <Archive className="size-3" aria-hidden="true" />
                Archived 2026
              </span>
            )}
            {latestCitations.low_confidence && (
              <span className="inline-flex items-center gap-1 rounded border border-rose-500/30 bg-rose-500/10 px-2 py-0.5 font-mono text-[11px] text-rose-300">
                <AlertTriangle className="size-3" aria-hidden="true" />
                Low Confidence
              </span>
            )}
          </div>
        )}
      </div>

      <div className="flex-1 space-y-2.5 overflow-y-auto p-4">
        {!latestCitations ? (
          <div className="border-border/70 bg-muted/30 text-muted-foreground flex h-full min-h-[180px] flex-col items-center justify-center rounded-lg border border-dashed p-6 text-center">
            <FileText className="mb-2 size-6 opacity-50" aria-hidden="true" />
            <p className="text-xs font-medium">Waiting for grounded retrieval...</p>
            <p className="mt-1 max-w-xs text-[11px] leading-relaxed">
              Structured citations stream here separately from spoken output whenever{' '}
              <code className="font-mono">search_knowledge_base</code> runs.
            </p>
          </div>
        ) : (
          <>
            <div className="border-border/70 bg-muted/40 rounded-lg border px-3 py-2">
              <p className="text-muted-foreground font-mono text-[10px] tracking-wider uppercase">
                Retrieved Query
              </p>
              <p className="mt-0.5 text-xs font-medium">{latestCitations.query}</p>
            </div>

            {latestCitations.citations.length === 0 ? (
              <p className="text-muted-foreground rounded-lg border border-dashed p-4 text-center text-xs">
                No verified chunks matched above confidence threshold.
              </p>
            ) : (
              <ul className="space-y-2.5">
                {latestCitations.citations.map((citation, idx) => (
                  <li
                    key={`${citation.doc_id}-${citation.section_heading}-${idx}`}
                    className="border-border/80 bg-background/60 hover:border-primary/40 rounded-lg border p-3 transition-colors"
                  >
                    <div className="flex flex-wrap items-start justify-between gap-2">
                      <div className="min-w-0 flex-1">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span className="text-primary font-mono text-[11px] font-bold">
                            [{idx + 1}]
                          </span>
                          <h3 className="text-sm leading-snug font-semibold">{citation.title}</h3>
                        </div>
                        <p className="text-muted-foreground mt-0.5 font-mono text-[11px]">
                          {citation.section_heading}
                        </p>
                      </div>

                      <div className="flex shrink-0 items-center gap-1.5">
                        <span
                          className={cn(
                            'rounded border px-1.5 py-0.5 font-mono text-[10px] font-medium',
                            citation.effective_year <= 2026
                              ? 'border-amber-500/30 bg-amber-500/10 text-amber-300'
                              : 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300'
                          )}
                        >
                          {citation.effective_year}
                        </span>
                        <span
                          title="Hybrid Dense + BM25 Reciprocal Rank Fusion score"
                          className="border-primary/30 bg-primary/10 text-primary rounded border px-1.5 py-0.5 font-mono text-[10px] font-semibold"
                        >
                          RRF {citation.score.toFixed(3)}
                        </span>
                      </div>
                    </div>

                    <p className="text-muted-foreground mt-2 text-xs leading-relaxed">
                      {citation.snippet}
                    </p>

                    <div className="border-border/60 mt-2.5 flex flex-wrap items-center justify-between gap-2 border-t pt-2">
                      <span className="text-muted-foreground font-mono text-[10px]">
                        {citation.doc_id}
                      </span>
                      {isHttpUrl(citation.source_url) ? (
                        <a
                          href={citation.source_url}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="text-primary inline-flex items-center gap-1 font-mono text-[10px] hover:underline"
                        >
                          Source
                          <ExternalLink className="size-2.5" aria-hidden="true" />
                        </a>
                      ) : (
                        <span className="text-muted-foreground truncate font-mono text-[10px]">
                          {citation.source_url}
                        </span>
                      )}
                    </div>
                  </li>
                ))}
              </ul>
            )}
          </>
        )}
      </div>
    </section>
  );
}
