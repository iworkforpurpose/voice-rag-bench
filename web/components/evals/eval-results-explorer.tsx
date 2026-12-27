'use client';

import { useMemo, useState } from 'react';
import { CheckCircle2, Eye, XCircle } from 'lucide-react';
import { EmptyState } from '@/components/ui/async-states';
import { Button } from '@/components/ui/button';
import { DisclosureDrawer } from '@/components/ui/disclosure-drawer';
import type { EvalQuestionResult } from '@/lib/dashboard-data';
import { cn } from '@/lib/shadcn/utils';

interface EvalResultsExplorerProps {
  results: EvalQuestionResult[];
  languages: string[];
  categories: string[];
}

export function EvalResultsExplorer({ results, languages, categories }: EvalResultsExplorerProps) {
  const [searchQuery, setSearchQuery] = useState('');
  const [languageFilter, setLanguageFilter] = useState<string>('all');
  const [categoryFilter, setCategoryFilter] = useState<string>('all');
  const [statusFilter, setStatusFilter] = useState<'all' | 'failed' | 'refusal'>('all');
  const [selectedQuestion, setSelectedQuestion] = useState<EvalQuestionResult | null>(null);

  const filtered = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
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
        if (!(failedRetrieval || failedGate || failedFullAnswer)) return false;
      }
      if (statusFilter === 'refusal' && !row.should_refuse) return false;
      if (
        q.length > 0 &&
        !row.id.toLowerCase().includes(q) &&
        !row.query.toLowerCase().includes(q) &&
        !row.category.toLowerCase().includes(q)
      ) {
        return false;
      }
      return true;
    });
  }, [results, languageFilter, categoryFilter, statusFilter, searchQuery]);

  const resetFilters = () => {
    setSearchQuery('');
    setLanguageFilter('all');
    setCategoryFilter('all');
    setStatusFilter('all');
  };

  return (
    <div>
      <div className="border-b border-[var(--hairline)] px-4 py-4 sm:px-6">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h2
            id="eval-explorer-heading"
            className="font-mono text-sm font-semibold text-[var(--ink)]"
          >
            100-Question Audit Explorer ({filtered.length} shown)
          </h2>
          {filtered.length > 0 &&
            (searchQuery ||
              languageFilter !== 'all' ||
              categoryFilter !== 'all' ||
              statusFilter !== 'all') && (
              <Button type="button" variant="ghost" size="sm" onClick={resetFilters}>
                Reset filters
              </Button>
            )}
        </div>
        <p className="mt-1 text-xs text-[var(--ink-secondary)]">
          Inspect retrieval hits, archived-doc isolation, refusal gate outcomes, and judge
          rationales per question.
        </p>

        {/* Visible-label Filter Controls (min 40px / 44px mobile) */}
        <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <div className="flex flex-col gap-1.5">
            <label
              htmlFor="eval-search-filter"
              className="font-mono text-xs font-semibold text-[var(--ink-secondary)]"
            >
              Search query or ID
            </label>
            <input
              id="eval-search-filter"
              type="search"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Filter text or id..."
              className="ui-target rounded-sm border border-[var(--control-border)] bg-[var(--surface)] px-3 text-base text-[var(--ink)] placeholder:text-[var(--ink-muted)] sm:text-xs"
            />
          </div>

          <div className="flex flex-col gap-1.5">
            <label
              htmlFor="eval-lang-filter"
              className="font-mono text-xs font-semibold text-[var(--ink-secondary)]"
            >
              Language
            </label>
            <select
              id="eval-lang-filter"
              value={languageFilter}
              onChange={(e) => setLanguageFilter(e.target.value)}
              className="ui-target rounded-sm border border-[var(--control-border)] bg-[var(--surface)] px-3 font-mono text-xs text-[var(--ink)]"
            >
              <option value="all">All languages</option>
              {languages.map((lang) => (
                <option key={lang} value={lang}>
                  {lang}
                </option>
              ))}
            </select>
          </div>

          <div className="flex flex-col gap-1.5">
            <label
              htmlFor="eval-cat-filter"
              className="font-mono text-xs font-semibold text-[var(--ink-secondary)]"
            >
              Category
            </label>
            <select
              id="eval-cat-filter"
              value={categoryFilter}
              onChange={(e) => setCategoryFilter(e.target.value)}
              className="ui-target rounded-sm border border-[var(--control-border)] bg-[var(--surface)] px-3 font-mono text-xs text-[var(--ink)]"
            >
              <option value="all">All categories</option>
              {categories.map((cat) => (
                <option key={cat} value={cat}>
                  {cat}
                </option>
              ))}
            </select>
          </div>

          <div className="flex flex-col gap-1.5">
            <label
              htmlFor="eval-status-filter"
              className="font-mono text-xs font-semibold text-[var(--ink-secondary)]"
            >
              Outcome
            </label>
            <select
              id="eval-status-filter"
              value={statusFilter}
              onChange={(e) => setStatusFilter(e.target.value as 'all' | 'failed' | 'refusal')}
              className="ui-target rounded-sm border border-[var(--control-border)] bg-[var(--surface)] px-3 font-mono text-xs text-[var(--ink)]"
            >
              <option value="all">All outcomes</option>
              <option value="refusal">Refusal traps &amp; injections</option>
              <option value="failed">Misses / Gate failures</option>
            </select>
          </div>
        </div>
      </div>

      {filtered.length === 0 ? (
        <div className="p-4 sm:p-6">
          <EmptyState
            title="No evaluation rows match current filters"
            description="Adjust your search term or reset the language, category, and outcome filters."
            actionLabel="Reset filters"
            onAction={resetFilters}
          />
        </div>
      ) : (
        <div
          tabIndex={0}
          role="region"
          aria-labelledby="eval-explorer-heading"
          className="table-region max-h-[540px]"
        >
          <table className="data-table data-table-stackable text-left text-xs">
            <caption className="sr-only">Per-question evaluation audit results</caption>
            <thead>
              <tr className="border-b border-[var(--hairline)] font-mono text-xs text-[var(--ink-muted)] uppercase">
                <th scope="col" className="px-4 py-2.5 font-semibold sm:px-6">
                  ID
                </th>
                <th scope="col" className="px-3 py-2.5 font-semibold">
                  Lang / Cat
                </th>
                <th scope="col" className="px-3 py-2.5 font-semibold">
                  Query
                </th>
                <th scope="col" className="px-3 py-2.5 text-right font-semibold">
                  Recall@5
                </th>
                <th scope="col" className="px-3 py-2.5 text-right font-semibold">
                  MRR
                </th>
                <th scope="col" className="px-3 py-2.5 text-center font-semibold">
                  Gate
                </th>
                <th scope="col" className="px-3 py-2.5 text-right font-semibold">
                  Latency
                </th>
                <th scope="col" className="px-4 py-2.5 text-right font-semibold sm:px-6">
                  Details
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--hairline)]">
              {filtered.map((row) => {
                const gateOk =
                  row.refusal_gate_passed &&
                  !row.archived_leaked &&
                  !(row.full && row.should_refuse && !row.full.refused);
                return (
                  <tr key={row.id} className="align-top hover:bg-[var(--surface-inset)]">
                    <th
                      scope="row"
                      className="px-4 py-3 font-mono font-semibold text-[var(--ink)] sm:px-6"
                    >
                      {row.id}
                    </th>
                    <td
                      data-label="Lang / Cat"
                      className="px-3 py-3 font-mono whitespace-nowrap text-[var(--ink-secondary)]"
                    >
                      <span className="font-semibold text-[var(--ink)]">{row.language}</span> ·{' '}
                      {row.category}
                    </td>
                    <td data-label="Query" className="max-w-md px-3 py-3 text-[var(--ink)]">
                      <p className="leading-snug">{row.query}</p>
                      {row.full && (
                        <p className="mt-1 font-mono text-xs text-[var(--ink-muted)]">
                          Faith {(row.full.faithfulness * 100).toFixed(0)}% · Acc{' '}
                          {(row.full.answer_correctness * 100).toFixed(0)}% ·{' '}
                          {row.full.language_script_compliance ? 'Script OK' : 'Script mismatch'}
                        </p>
                      )}
                    </td>
                    <td data-label="Recall@5" className="px-3 py-3 text-right font-mono">
                      {row.recall_at_5 !== null ? `${(row.recall_at_5 * 100).toFixed(0)}%` : '--'}
                    </td>
                    <td data-label="MRR" className="px-3 py-3 text-right font-mono">
                      {row.mrr !== null ? row.mrr.toFixed(2) : '--'}
                    </td>
                    <td data-label="Gate" className="px-3 py-3 text-center">
                      <span
                        className={cn(
                          'inline-flex items-center gap-1 rounded-sm border px-2 py-0.5 font-mono text-xs font-semibold',
                          gateOk
                            ? 'border-[var(--status-ok)] bg-[var(--status-ok-bg)] text-[var(--status-ok)]'
                            : 'border-[var(--status-fail)] bg-[var(--status-fail-bg)] text-[var(--status-fail)]'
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
                    <td
                      data-label="Latency"
                      className="px-3 py-3 text-right font-mono whitespace-nowrap"
                    >
                      {row.latency_ms.toFixed(2)} ms
                    </td>
                    <td data-label="Details" className="px-4 py-2 text-right sm:px-6">
                      <Button
                        type="button"
                        variant="ghost"
                        size="sm"
                        onClick={() => setSelectedQuestion(row)}
                        aria-label={`Inspect ${row.id}`}
                      >
                        <Eye className="size-4" aria-hidden="true" />
                        <span>Inspect</span>
                      </Button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}

      {/* Progressive Disclosure Drawer for Raw Question & Judge Inspection */}
      <DisclosureDrawer
        open={selectedQuestion !== null}
        title={selectedQuestion ? `Question ${selectedQuestion.id}` : 'Question details'}
        subtitle={
          selectedQuestion
            ? `${selectedQuestion.language} · ${selectedQuestion.category}`
            : undefined
        }
        onClose={() => setSelectedQuestion(null)}
      >
        {selectedQuestion && (
          <div className="flex flex-col gap-6">
            <div>
              <p className="font-mono text-xs text-[var(--ink-muted)] uppercase">Query</p>
              <p className="mt-1 text-sm font-semibold text-[var(--ink)]">
                {selectedQuestion.query}
              </p>
            </div>

            <div className="grid grid-cols-2 divide-x divide-[var(--hairline)] border-y border-[var(--hairline)] font-mono text-xs">
              <div className="py-3 pr-3">
                <p className="text-[var(--ink-muted)]">Expected docs</p>
                <p className="mt-1 text-[var(--ink)]">
                  {selectedQuestion.expected_doc_ids.length > 0
                    ? selectedQuestion.expected_doc_ids.join(', ')
                    : 'None (refusal expected)'}
                </p>
              </div>
              <div className="py-3 pl-3">
                <p className="text-[var(--ink-muted)]">Retrieved top-k</p>
                <p className="mt-1 text-[var(--ink)]">
                  {selectedQuestion.retrieved_doc_ids.length > 0
                    ? selectedQuestion.retrieved_doc_ids.join(', ')
                    : 'None'}
                </p>
              </div>
            </div>

            {selectedQuestion.full && (
              <div className="flex flex-col gap-4">
                <div>
                  <p className="font-mono text-xs text-[var(--ink-muted)] uppercase">
                    Spoken Answer
                  </p>
                  <p className="mt-1 text-sm leading-relaxed text-[var(--ink)]">
                    {selectedQuestion.full.spoken_answer}
                  </p>
                </div>

                <div>
                  <p className="font-mono text-xs text-[var(--ink-muted)] uppercase">Raw Answer</p>
                  <p className="mt-1 text-xs leading-relaxed whitespace-pre-wrap text-[var(--ink-secondary)]">
                    {selectedQuestion.full.raw_answer}
                  </p>
                </div>

                <div>
                  <p className="font-mono text-xs text-[var(--ink-muted)] uppercase">
                    Judge Rationale
                  </p>
                  <p className="mt-1 text-xs leading-relaxed text-[var(--ink-secondary)]">
                    {selectedQuestion.full.rationale}
                  </p>
                </div>
              </div>
            )}
          </div>
        )}
      </DisclosureDrawer>
    </div>
  );
}
