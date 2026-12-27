'use client';

import { AlertTriangle, Archive, ExternalLink } from 'lucide-react';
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
      className="flex flex-col rounded-sm border border-[var(--hairline)] bg-[var(--surface)]"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--hairline)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2">
          <h2
            id="citations-panel-heading"
            className="font-mono text-xs font-semibold tracking-wide text-[var(--ink)] uppercase"
          >
            Source Citations
          </h2>
          <span className="font-mono text-xs text-[var(--ink-muted)]">rag.citations</span>
        </div>

        {latestCitations && (
          <div className="flex flex-wrap items-center gap-2 font-mono text-xs tabular-nums">
            <span className="text-[var(--ink-secondary)]">
              {latestCitations.citations.length} docs · {latestCitations.latency_ms.toFixed(1)} ms
            </span>
            {latestCitations.include_archived && (
              <span className="inline-flex items-center gap-1 rounded-sm border border-[var(--status-warn)] bg-[var(--status-warn-bg)] px-2 py-0.5 text-xs font-semibold text-[var(--status-warn)]">
                <Archive className="size-3" aria-hidden="true" />
                Archived 2026
              </span>
            )}
            {latestCitations.low_confidence && (
              <span className="inline-flex items-center gap-1 rounded-sm border border-[var(--status-fail)] bg-[var(--status-fail-bg)] px-2 py-0.5 text-xs font-semibold text-[var(--status-fail)]">
                <AlertTriangle className="size-3" aria-hidden="true" />
                Low Confidence
              </span>
            )}
          </div>
        )}
      </div>

      {!latestCitations ? (
        <div className="px-4 py-5 sm:px-5">
          <p className="font-mono text-xs font-semibold text-[var(--ink)]">
            Awaiting grounded retrieval
          </p>
          <p className="mt-1 text-xs leading-relaxed text-[var(--ink-secondary)]">
            Structured citation chunks, hybrid Dense + BM25 RRF scores, and effective-year filters
            stream separately from spoken replies when{' '}
            <code className="font-mono text-[var(--ink)]">search_knowledge_base</code> runs.
          </p>
        </div>
      ) : (
        <div>
          <div className="border-b border-[var(--hairline)] bg-[var(--surface-inset)] px-4 py-2.5 sm:px-5">
            <p className="font-mono text-xs text-[var(--ink-muted)] uppercase">Retrieved Query</p>
            <p className="mt-1 text-sm font-semibold text-[var(--ink)]">{latestCitations.query}</p>
          </div>

          {latestCitations.citations.length === 0 ? (
            <div className="px-4 py-6 sm:px-5">
              <p className="font-mono text-xs font-semibold text-[var(--ink)]">
                No verified chunks above threshold
              </p>
              <p className="mt-1 text-xs text-[var(--ink-secondary)]">
                The guardrail refused or flagged low retrieval confidence for this turn.
              </p>
            </div>
          ) : (
            <ul className="divide-y divide-[var(--hairline)]">
              {latestCitations.citations.map((citation, idx) => (
                <li
                  key={`${citation.doc_id}-${citation.section_heading}-${idx}`}
                  className="px-4 py-4 sm:px-5"
                >
                  <div className="flex flex-wrap items-baseline justify-between gap-2">
                    <div className="min-w-0 flex-1">
                      <h3 className="text-sm font-semibold text-[var(--ink)]">
                        <span className="mr-2 font-mono text-xs text-[var(--accent)] tabular-nums">
                          [{idx + 1}]
                        </span>
                        {citation.title}
                      </h3>
                      <p className="mt-1 font-mono text-xs text-[var(--ink-muted)]">
                        {citation.section_heading}
                      </p>
                    </div>

                    <div className="flex shrink-0 items-center gap-2 font-mono text-xs tabular-nums">
                      <span
                        className={cn(
                          'rounded-sm border px-1.5 py-0.5 font-semibold',
                          citation.effective_year <= 2026
                            ? 'border-[var(--status-warn)] bg-[var(--status-warn-bg)] text-[var(--status-warn)]'
                            : 'border-[var(--hairline)] bg-[var(--surface-inset)] text-[var(--ink-secondary)]'
                        )}
                      >
                        {citation.effective_year}
                      </span>
                      <span
                        title="Hybrid Dense + BM25 Reciprocal Rank Fusion score"
                        className="font-semibold text-[var(--ink)]"
                      >
                        RRF {citation.score.toFixed(3)}
                      </span>
                    </div>
                  </div>

                  <p className="mt-2 text-xs leading-relaxed text-[var(--ink-secondary)]">
                    {citation.snippet}
                  </p>

                  <div className="mt-2 flex flex-wrap items-center justify-between gap-2 font-mono text-xs text-[var(--ink-muted)]">
                    <span>{citation.doc_id}</span>
                    {isHttpUrl(citation.source_url) ? (
                      <a
                        href={citation.source_url}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="inline-flex items-center gap-1 font-semibold text-[var(--accent)] hover:underline"
                      >
                        <span>Source</span>
                        <ExternalLink className="size-3" aria-hidden="true" />
                      </a>
                    ) : (
                      <span className="truncate">{citation.source_url}</span>
                    )}
                  </div>
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
    </section>
  );
}
