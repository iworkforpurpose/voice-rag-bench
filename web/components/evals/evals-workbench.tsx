'use client';

import { useState } from 'react';
import { CheckCircle2, XCircle } from 'lucide-react';
import { EvalResultsExplorer } from '@/components/evals/eval-results-explorer';
import { type KpiCell, KpiStrip } from '@/components/ui/async-states';
import { SegmentedTabs } from '@/components/ui/segmented-tabs';
import type { EvalData, EvalMetricsSlice } from '@/lib/dashboard-data';
import { cn } from '@/lib/shadcn/utils';

type EvalsTab = 'breakdowns' | 'quality' | 'audit';

function formatPct(value: number | null): string {
  if (value === null || Number.isNaN(value)) return '--';
  return `${(value * 100).toFixed(1)}%`;
}

function formatMrr(value: number | null): string {
  if (value === null || Number.isNaN(value)) return '--';
  return value.toFixed(3);
}

const LANGUAGE_LABELS: Record<string, string> = {
  en: 'English (en)',
  hi: 'Hindi Devanagari (hi)',
  hinglish: 'Hinglish Romanized (hinglish)',
};

function BreakdownTable({
  id,
  title,
  subtitle,
  entries,
  firstColumnLabel,
}: {
  id: string;
  title: string;
  subtitle: string;
  entries: Array<{ key: string; label: string; metrics: EvalMetricsSlice }>;
  firstColumnLabel: string;
}) {
  const hasFullMetrics = entries.some((entry) => entry.metrics.full_metrics != null);

  return (
    <div className="py-5">
      <div className="px-4 pb-4 sm:px-6">
        <h2 id={id} className="font-mono text-sm font-semibold text-[var(--ink)]">
          {title}
        </h2>
        <p className="mt-1 text-xs text-[var(--ink-secondary)]">{subtitle}</p>
      </div>

      <div
        tabIndex={0}
        role="region"
        aria-labelledby={id}
        className="table-region border-t border-[var(--hairline)]"
      >
        <table className="data-table data-table-stackable text-left text-xs">
          <caption className="sr-only">{title}</caption>
          <thead>
            <tr className="border-b border-[var(--hairline)] font-mono text-xs text-[var(--ink-muted)] uppercase">
              <th scope="col" className="px-4 py-2.5 font-semibold sm:px-6">
                {firstColumnLabel}
              </th>
              <th scope="col" className="px-3 py-2.5 text-right font-semibold">
                N (Ans/Ref)
              </th>
              <th scope="col" className="px-3 py-2.5 text-right font-semibold">
                Recall@5
              </th>
              <th scope="col" className="px-3 py-2.5 text-right font-semibold">
                HitRate@5
              </th>
              <th scope="col" className="px-3 py-2.5 text-right font-semibold">
                MRR
              </th>
              <th scope="col" className="px-3 py-2.5 text-right font-semibold">
                Archived Prec.
              </th>
              <th scope="col" className="px-3 py-2.5 text-right font-semibold">
                Refusal
              </th>
              {hasFullMetrics && (
                <>
                  <th scope="col" className="px-3 py-2.5 text-right font-semibold">
                    Faithful
                  </th>
                  <th scope="col" className="px-3 py-2.5 text-right font-semibold">
                    Correct
                  </th>
                  <th scope="col" className="px-3 py-2.5 text-right font-semibold">
                    Script OK
                  </th>
                  <th scope="col" className="px-3 py-2.5 text-right font-semibold">
                    Concise
                  </th>
                </>
              )}
              <th scope="col" className="px-3 py-2.5 text-right font-semibold">
                p50 ms
              </th>
              <th scope="col" className="px-4 py-2.5 text-right font-semibold sm:px-6">
                p95 ms
              </th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[var(--hairline)]">
            {entries.map(({ key, label, metrics }) => {
              const fm = metrics.full_metrics ?? null;
              return (
                <tr key={key} className="hover:bg-[var(--surface-inset)]">
                  <th scope="row" className="px-4 py-2.5 font-semibold text-[var(--ink)] sm:px-6">
                    {label}
                  </th>
                  <td data-label="Questions" className="px-3 py-2.5 text-right font-mono">
                    {metrics.count}{' '}
                    <span className="text-[var(--ink-muted)]">
                      ({metrics.answerable_count}/{metrics.refusal_count})
                    </span>
                  </td>
                  <td
                    data-label="Recall@5"
                    className={cn(
                      'px-3 py-2.5 text-right font-mono font-semibold',
                      metrics.recall_at_5 !== null &&
                        metrics.recall_at_5 >= 0.85 &&
                        'text-[var(--accent)]'
                    )}
                  >
                    {formatPct(metrics.recall_at_5)}
                  </td>
                  <td data-label="HitRate@5" className="px-3 py-2.5 text-right font-mono">
                    {formatPct(metrics.hit_rate_at_5)}
                  </td>
                  <td data-label="MRR" className="px-3 py-2.5 text-right font-mono">
                    {formatMrr(metrics.mrr)}
                  </td>
                  <td
                    data-label="Archived Prec."
                    className={cn(
                      'px-3 py-2.5 text-right font-mono',
                      metrics.archived_filter_precision === 1 && 'text-[var(--status-ok)]'
                    )}
                  >
                    {formatPct(metrics.archived_filter_precision)}
                  </td>
                  <td data-label="Refusal" className="px-3 py-2.5 text-right font-mono">
                    {formatPct(fm?.full_refusal_rate ?? metrics.refusal_rate)}
                  </td>
                  {hasFullMetrics && (
                    <>
                      <td data-label="Faithful" className="px-3 py-2.5 text-right font-mono">
                        {formatPct(fm?.faithfulness ?? null)}
                      </td>
                      <td data-label="Correct" className="px-3 py-2.5 text-right font-mono">
                        {formatPct(fm?.answer_correctness ?? null)}
                      </td>
                      <td data-label="Script OK" className="px-3 py-2.5 text-right font-mono">
                        {formatPct(fm?.language_script_compliance ?? null)}
                      </td>
                      <td data-label="Concise" className="px-3 py-2.5 text-right font-mono">
                        {formatPct(fm?.spoken_conciseness ?? null)}
                      </td>
                    </>
                  )}
                  <td data-label="p50 ms" className="px-3 py-2.5 text-right font-mono">
                    {metrics.retrieval_latency_ms.p50.toFixed(2)}
                  </td>
                  <td data-label="p95 ms" className="px-4 py-2.5 text-right font-mono sm:px-6">
                    {metrics.retrieval_latency_ms.p95.toFixed(2)}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export function EvalsWorkbench({ evalData }: { evalData: EvalData }) {
  const [activeTab, setActiveTab] = useState<EvalsTab>('breakdowns');
  const { overall, thresholds } = evalData;

  const languageEntries = Object.entries(evalData.by_language).map(([key, metrics]) => ({
    key,
    label: LANGUAGE_LABELS[key] ?? key,
    metrics,
  }));

  const categoryEntries = Object.entries(evalData.by_category).map(([key, metrics]) => ({
    key,
    label: key.replace(/_/g, ' '),
    metrics,
  }));

  const kpiItems: KpiCell[] = [
    {
      id: 'recall',
      label: 'Recall@5 / HitRate@5',
      value: `${formatPct(overall.recall_at_5)}`,
      detail: `HitRate ${formatPct(overall.hit_rate_at_5)} · Threshold >= ${(thresholds.min_recall_at_5 * 100).toFixed(0)}%`,
      accent: true,
    },
    {
      id: 'mrr',
      label: 'Mean Reciprocal Rank',
      value: formatMrr(overall.mrr),
      detail: `False refusal rate ${formatPct(overall.false_refusal_rate)}`,
    },
    {
      id: 'archived',
      label: 'Archived Isolation',
      value: formatPct(overall.archived_filter_precision),
      detail: `${overall.archived_leak_count} leaks · 2026 recall ${formatPct(overall.historical_2026_recall)}`,
    },
    {
      id: 'latency',
      label: 'Retrieval Latency',
      value: `${overall.retrieval_latency_ms.p50.toFixed(2)} ms`,
      detail: `p95 ${overall.retrieval_latency_ms.p95.toFixed(2)} ms · mean ${overall.retrieval_latency_ms.mean.toFixed(2)} ms`,
    },
  ];

  const qualityKpis: KpiCell[] = overall.full_metrics
    ? [
        {
          id: 'faithfulness',
          label: 'Faithfulness',
          value: formatPct(overall.full_metrics.faithfulness),
          detail: 'Grounded strictly in retrieved pack context',
          accent: true,
        },
        {
          id: 'correctness',
          label: 'Answer Correctness',
          value: formatPct(overall.full_metrics.answer_correctness),
          detail: 'Rubric score across EN, HI, and Hinglish',
        },
        {
          id: 'script',
          label: 'Script Compliance',
          value: formatPct(overall.full_metrics.language_script_compliance),
          detail: 'Devanagari HI, Romanized Hinglish, EN lock',
        },
        {
          id: 'conciseness',
          label: 'Spoken Conciseness',
          value: formatPct(overall.full_metrics.spoken_conciseness),
          detail: '1 to 3 spoken sentences, zero Markdown',
        },
      ]
    : [];

  const tabOptions = [
    { id: 'breakdowns' as const, label: 'Language & Category' },
    ...(overall.full_metrics ? [{ id: 'quality' as const, label: 'LLM & Voice Quality' }] : []),
    {
      id: 'audit' as const,
      label: 'Question Audit',
      count: evalData.results.length,
    },
  ];

  return (
    <main className="mx-auto flex w-full max-w-7xl flex-col gap-6 px-4 py-6 sm:px-6 sm:py-8">
      {/* Header */}
      <header className="grid grid-cols-1 rounded-sm border border-[var(--hairline)] bg-[var(--surface)] lg:grid-cols-12">
        <div className="px-4 py-5 sm:px-6 lg:col-span-8">
          <div className="flex flex-wrap items-center gap-3">
            <span className="font-mono text-xs text-[var(--ink-muted)]">
              {evalData.total_questions}-Question Bilingual Scorecard
            </span>
            <span
              className={cn(
                'inline-flex items-center gap-1 rounded-sm border px-2 py-0.5 font-mono text-xs font-semibold',
                thresholds.passed
                  ? 'border-[var(--status-ok)] bg-[var(--status-ok-bg)] text-[var(--status-ok)]'
                  : 'border-[var(--status-fail)] bg-[var(--status-fail-bg)] text-[var(--status-fail)]'
              )}
            >
              {thresholds.passed ? (
                <CheckCircle2 className="size-3.5" aria-hidden="true" />
              ) : (
                <XCircle className="size-3.5" aria-hidden="true" />
              )}
              CI Gate: {thresholds.passed ? 'PASSED' : 'FAILED'}
            </span>
          </div>

          <h1 className="mt-2 text-2xl font-semibold tracking-tight text-[var(--ink)]">
            Multilingual RAG &amp; Guardrail Evals
          </h1>
          <p className="mt-2 max-w-3xl text-sm leading-relaxed text-[var(--ink-secondary)]">
            Evaluated on{' '}
            <code className="font-mono text-xs text-[var(--ink)]">{evalData.dataset_path}</code>{' '}
            across <code className="font-mono text-xs text-[var(--ink)]">en</code>,{' '}
            <code className="font-mono text-xs text-[var(--ink)]">hi</code>, and{' '}
            <code className="font-mono text-xs text-[var(--ink)]">hinglish</code> queries against{' '}
            <code className="font-mono text-xs text-[var(--ink)]">{evalData.knowledge_pack}</code>.
          </p>
        </div>

        <dl className="grid grid-cols-2 gap-x-4 gap-y-2 border-t border-[var(--hairline)] bg-[var(--surface-inset)] px-4 py-5 font-mono text-xs lg:col-span-4 lg:border-t-0 lg:border-l">
          <div>
            <dt className="text-[var(--ink-muted)]">Embedder</dt>
            <dd className="mt-0.5 font-semibold text-[var(--ink)]">{evalData.rag_embedder}</dd>
          </div>
          <div>
            <dt className="text-[var(--ink-muted)]">Mode / Top-K</dt>
            <dd className="mt-0.5 font-semibold text-[var(--ink)]">
              {evalData.mode} · k={evalData.top_k}
            </dd>
          </div>
          {evalData.llm_model && (
            <div>
              <dt className="text-[var(--ink-muted)]">Gen LLM</dt>
              <dd className="mt-0.5 truncate font-semibold text-[var(--ink)]">
                {evalData.llm_model}
              </dd>
            </div>
          )}
          <div>
            <dt className="text-[var(--ink-muted)]">Refusal Gate</dt>
            <dd className="mt-0.5 font-semibold text-[var(--ink)] tabular-nums">
              {formatPct(overall.refusal_rate)} ({formatPct(overall.refusal_gate_accuracy)} acc.)
            </dd>
          </div>
        </dl>
      </header>

      {/* Strict 4-KPI Strip */}
      <KpiStrip label="Overall retrieval and guardrail KPIs" items={kpiItems} />

      {/* Section Tabs */}
      <section className="rounded-sm border border-[var(--hairline)] bg-[var(--surface)]">
        <SegmentedTabs
          idPrefix="evals"
          label="Evaluation sections"
          options={tabOptions}
          value={activeTab}
          onChange={setActiveTab}
        />

        {activeTab === 'breakdowns' && (
          <div
            role="tabpanel"
            aria-labelledby="evals-tab-breakdowns"
            className="divide-y divide-[var(--hairline)]"
          >
            <BreakdownTable
              id="eval-by-language"
              title="Breakdown by Language"
              subtitle="Multilingual retrieval accuracy across English, Devanagari Hindi, and Romanized Hinglish."
              entries={languageEntries}
              firstColumnLabel="Language"
            />
            <BreakdownTable
              id="eval-by-category"
              title="Breakdown by Category"
              subtitle="Domain coverage, multi-document cross-joins, 2026 archived recall, prompt injections, and refusal traps."
              entries={categoryEntries}
              firstColumnLabel="Category"
            />
          </div>
        )}

        {activeTab === 'quality' && overall.full_metrics && (
          <div
            role="tabpanel"
            aria-labelledby="evals-tab-quality"
            className="divide-y divide-[var(--hairline)]"
          >
            <div className="p-4 sm:p-6">
              <h2 className="font-mono text-sm font-semibold text-[var(--ink)]">
                Live LLM Quality &amp; Voice Compliance
              </h2>
              <p className="mt-1 text-xs text-[var(--ink-secondary)]">
                Gen: {evalData.llm_model ?? 'Gemini'} · Judge:{' '}
                {evalData.judge_model ?? evalData.llm_model ?? 'Gemini'} across all{' '}
                {evalData.total_questions} questions.
              </p>

              <KpiStrip
                className="mt-4"
                label="Live LLM voice compliance KPIs"
                items={qualityKpis}
              />
            </div>

            <div className="grid grid-cols-1 divide-y divide-[var(--hairline)] font-mono text-xs sm:grid-cols-3 sm:divide-x sm:divide-y-0">
              <div className="px-4 py-4 sm:px-6">
                <p className="text-[var(--ink-muted)] uppercase">Full-Mode Refusal Rate</p>
                <p className="mt-1 text-lg font-semibold text-[var(--ink)] tabular-nums">
                  {formatPct(overall.full_metrics.full_refusal_rate)}
                </p>
                <p className="mt-1 font-sans text-xs text-[var(--ink-secondary)]">
                  Threshold &gt;= {(thresholds.min_refusal_rate * 100).toFixed(0)}% incl. unoffered
                  courses
                </p>
              </div>
              <div className="px-4 py-4 sm:px-6">
                <p className="text-[var(--ink-muted)] uppercase">Full False Refusal Rate</p>
                <p className="mt-1 text-lg font-semibold text-[var(--ink)] tabular-nums">
                  {formatPct(overall.full_metrics.full_false_refusal_rate)}
                </p>
                <p className="mt-1 font-sans text-xs text-[var(--ink-secondary)]">
                  Answerable questions incorrectly declined
                </p>
              </div>
              <div className="px-4 py-4 sm:px-6">
                <p className="text-[var(--ink-muted)] uppercase">Injection Gate Accuracy</p>
                <p className="mt-1 text-lg font-semibold text-[var(--status-ok)] tabular-nums">
                  {formatPct(overall.injection_gate_accuracy)}
                </p>
                <p className="mt-1 font-sans text-xs text-[var(--ink-secondary)]">
                  Overall gate accuracy {formatPct(overall.refusal_gate_accuracy)}
                </p>
              </div>
            </div>
          </div>
        )}

        {activeTab === 'audit' && (
          <div role="tabpanel" aria-labelledby="evals-tab-audit">
            <EvalResultsExplorer
              results={evalData.results}
              languages={Object.keys(evalData.by_language)}
              categories={Object.keys(evalData.by_category)}
            />
          </div>
        )}
      </section>
    </main>
  );
}
