'use client';

import { useMemo, useState } from 'react';
import { CheckCircle2, Filter, XCircle } from 'lucide-react';
import type { EvalQuestionResult } from '@/lib/dashboard-data';
import { cn } from '@/lib/shadcn/utils';

interface EvalResultsExplorerProps {
  results: EvalQuestionResult[];
  languages: string[];
  categories: string[];
}

export function EvalResultsExplorer({ results, languages, categories }: EvalResultsExplorerProps) {
  const [languageFilter, setLanguageFilter] = useState<string>('all');
  const [categoryFilter, setCategoryFilter] = useState<string>('all');
  const [statusFilter, setStatusFilter] = useState<'all' | 'failed' | 'refusal'>('all');

  const filtered = useMemo(() => {
    return results.filter((row) => {
      if (languageFilter !== 'all' && row.language !== languageFilter) return false;
      if (categoryFilter !== 'all' && row.category !== categoryFilter) return false;
      if (statusFilter === 'failed') {
        const failedRetrieval = !row.should_refuse && (row.hit_at_5 ?? 0) < 1;
        const failedFullRefusal = row.full ? row.should_refuse && !row.full.refused : false;
        const failedFullAnswer = row.full
          ? !row.should_refuse &&
            (row.full.refused ||
              row.full.answer_correctness < 0.7 ||
              row.full.faithfulness < 0.7 ||
              !row.full.language_script_compliance ||
              !row.full.spoken_conciseness)
          : false;
        const failedGate = !row.refusal_gate_passed || row.archived_leaked || failedFullRefusal;
        return failedRetrieval || failedGate || failedFullAnswer;
      }
      if (statusFilter === 'refusal' && !row.should_refuse) return false;
      return true;
    });
  }, [results, languageFilter, categoryFilter, statusFilter]);

  return (
    <section className="border-border bg-card rounded-xl border">
      <div className="border-border/80 flex flex-wrap items-center justify-between gap-3 border-b px-4 py-3.5 sm:px-6">
        <div>
          <h2
            id="eval-explorer-heading"
            className="flex items-center gap-2 font-mono text-xs font-semibold tracking-wider uppercase"
          >
            <Filter className="text-primary size-3.5" aria-hidden="true" />
            100-Question Audit Explorer ({filtered.length} shown)
          </h2>
          <p className="text-muted-foreground mt-0.5 text-xs">
            Inspect per-question retrieval hits, MRR, archived-doc isolation, and refusal gate
            outcomes.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <label className="sr-only" htmlFor="eval-lang-filter">
            Filter by language
          </label>
          <select
            id="eval-lang-filter"
            value={languageFilter}
            onChange={(e) => setLanguageFilter(e.target.value)}
            className="border-border bg-background rounded-md border px-2.5 py-1.5 font-mono text-xs"
          >
            <option value="all">All languages</option>
            {languages.map((lang) => (
              <option key={lang} value={lang}>
                {lang}
              </option>
            ))}
          </select>

          <label className="sr-only" htmlFor="eval-cat-filter">
            Filter by category
          </label>
          <select
            id="eval-cat-filter"
            value={categoryFilter}
            onChange={(e) => setCategoryFilter(e.target.value)}
            className="border-border bg-background rounded-md border px-2.5 py-1.5 font-mono text-xs"
          >
            <option value="all">All categories</option>
            {categories.map((cat) => (
              <option key={cat} value={cat}>
                {cat}
              </option>
            ))}
          </select>

          <label className="sr-only" htmlFor="eval-status-filter">
            Filter by outcome
          </label>
          <select
            id="eval-status-filter"
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value as 'all' | 'failed' | 'refusal')}
            className="border-border bg-background rounded-md border px-2.5 py-1.5 font-mono text-xs"
          >
            <option value="all">All outcomes</option>
            <option value="refusal">Refusal traps &amp; injections</option>
            <option value="failed">Misses / Gate failures</option>
          </select>
        </div>
      </div>

      <div
        tabIndex={0}
        role="region"
        aria-labelledby="eval-explorer-heading"
        className="table-region max-h-[480px]"
      >
        <table className="data-table text-left text-xs">
          <caption className="sr-only">Per-question evaluation audit results</caption>
          <thead>
            <tr className="border-border text-muted-foreground border-b font-mono text-[10px] uppercase">
              <th scope="col" className="px-4 py-2.5 font-medium">
                ID
              </th>
              <th scope="col" className="px-3 py-2.5 font-medium">
                Lang / Cat
              </th>
              <th scope="col" className="px-3 py-2.5 font-medium">
                Query
              </th>
              <th scope="col" className="px-3 py-2.5 text-right font-medium">
                Recall@5
              </th>
              <th scope="col" className="px-3 py-2.5 text-right font-medium">
                MRR
              </th>
              <th scope="col" className="px-3 py-2.5 text-center font-medium">
                Gate
              </th>
              <th scope="col" className="px-4 py-2.5 text-right font-medium">
                Latency
              </th>
            </tr>
          </thead>
          <tbody className="divide-border/60 divide-y">
            {filtered.map((row) => {
              const gateOk =
                row.refusal_gate_passed &&
                !row.archived_leaked &&
                !(row.full && row.should_refuse && !row.full.refused);
              return (
                <tr key={row.id} className="hover:bg-muted/30 align-top transition-colors">
                  <th scope="row" className="px-4 py-2.5 font-mono text-[11px] font-semibold">
                    {row.id}
                  </th>
                  <td className="px-3 py-2.5 font-mono text-[11px] whitespace-nowrap">
                    <span className="border-border bg-muted rounded border px-1.5 py-0.5">
                      {row.language}
                    </span>{' '}
                    <span className="text-muted-foreground">{row.category}</span>
                  </td>
                  <td className="max-w-md px-3 py-2.5">
                    <p className="leading-snug">{row.query}</p>
                    {row.retrieved_doc_ids.length > 0 && (
                      <p className="text-muted-foreground mt-1 font-mono text-[10px]">
                        Top: {row.retrieved_doc_ids.slice(0, 3).join(', ')}
                      </p>
                    )}
                    {row.full && (
                      <div className="border-border/60 bg-background/40 mt-1.5 rounded border px-2 py-1.5">
                        <p className="text-muted-foreground line-clamp-2 text-[11px] leading-snug">
                          {row.full.spoken_answer}
                        </p>
                        <div className="mt-1 flex flex-wrap gap-1.5 font-mono text-[10px]">
                          <span className="text-emerald-300">
                            Faith {(row.full.faithfulness * 100).toFixed(0)}%
                          </span>
                          <span className="text-cyan-300">
                            Acc {(row.full.answer_correctness * 100).toFixed(0)}%
                          </span>
                          <span
                            className={
                              row.full.language_script_compliance
                                ? 'text-muted-foreground'
                                : 'text-rose-300'
                            }
                          >
                            {row.full.language_script_compliance ? 'Script ✓' : 'Script ✕'}
                          </span>
                          <span
                            className={
                              row.full.spoken_conciseness
                                ? 'text-muted-foreground'
                                : 'text-amber-300'
                            }
                          >
                            {row.full.spoken_conciseness ? 'Concise ✓' : 'Verbose'}
                          </span>
                          {row.full.refused && <span className="text-amber-300">Refused</span>}
                        </div>
                      </div>
                    )}
                  </td>
                  <td className="px-3 py-2.5 text-right font-mono">
                    {row.recall_at_5 !== null ? `${(row.recall_at_5 * 100).toFixed(0)}%` : '—'}
                  </td>
                  <td className="px-3 py-2.5 text-right font-mono">
                    {row.mrr !== null ? row.mrr.toFixed(2) : '—'}
                  </td>
                  <td className="px-3 py-2.5 text-center">
                    <span
                      className={cn(
                        'inline-flex items-center gap-1 rounded px-1.5 py-0.5 font-mono text-[10px]',
                        gateOk
                          ? 'bg-emerald-500/15 text-emerald-300'
                          : 'bg-rose-500/15 text-rose-300'
                      )}
                    >
                      {gateOk ? (
                        <>
                          <CheckCircle2 className="size-3" aria-hidden="true" />
                          PASS
                        </>
                      ) : (
                        <>
                          <XCircle className="size-3" aria-hidden="true" />
                          FAIL
                        </>
                      )}
                    </span>
                  </td>
                  <td className="px-4 py-2.5 text-right font-mono whitespace-nowrap">
                    {row.latency_ms.toFixed(2)} ms
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}
