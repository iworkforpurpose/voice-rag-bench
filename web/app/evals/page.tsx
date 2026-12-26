import { Archive, CheckCircle2, Clock, Cpu, ShieldAlert, Target, XCircle } from 'lucide-react';
import { EvalResultsExplorer } from '@/components/evals/eval-results-explorer';
import { type EvalMetricsSlice, getEvalData } from '@/lib/dashboard-data';
import { cn } from '@/lib/shadcn/utils';

export const dynamic = 'force-static';

function formatPct(value: number | null): string {
  if (value === null || Number.isNaN(value)) return '—';
  return `${(value * 100).toFixed(1)}%`;
}

function formatMrr(value: number | null): string {
  if (value === null || Number.isNaN(value)) return '—';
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
    <section className="border-border bg-card rounded-xl border">
      <div className="border-border/80 border-b px-4 py-3.5 sm:px-6">
        <h2 id={id} className="font-mono text-xs font-semibold tracking-wider uppercase">
          {title}
        </h2>
        <p className="text-muted-foreground mt-1 text-xs">{subtitle}</p>
      </div>

      <div tabIndex={0} role="region" aria-labelledby={id} className="table-region">
        <table className="data-table data-table-stackable text-left text-xs">
          <caption className="sr-only">{title}</caption>
          <thead>
            <tr className="border-border text-muted-foreground border-b font-mono text-[10px] uppercase">
              <th scope="col" className="px-4 py-2.5 font-medium sm:px-6">
                {firstColumnLabel}
              </th>
              <th scope="col" className="px-3 py-2.5 text-right font-medium">
                N (Ans / Ref)
              </th>
              <th scope="col" className="px-3 py-2.5 text-right font-medium">
                Recall@5
              </th>
              <th scope="col" className="px-3 py-2.5 text-right font-medium">
                HitRate@5
              </th>
              <th scope="col" className="px-3 py-2.5 text-right font-medium">
                MRR
              </th>
              <th scope="col" className="px-3 py-2.5 text-right font-medium">
                Archived Prec.
              </th>
              <th scope="col" className="px-3 py-2.5 text-right font-medium">
                Refusal Rate
              </th>
              {hasFullMetrics && (
                <>
                  <th scope="col" className="px-3 py-2.5 text-right font-medium">
                    Faithful
                  </th>
                  <th scope="col" className="px-3 py-2.5 text-right font-medium">
                    Correct
                  </th>
                  <th scope="col" className="px-3 py-2.5 text-right font-medium">
                    Script OK
                  </th>
                  <th scope="col" className="px-3 py-2.5 text-right font-medium">
                    Concise
                  </th>
                </>
              )}
              <th scope="col" className="px-3 py-2.5 text-right font-medium">
                p50 ms
              </th>
              <th scope="col" className="px-4 py-2.5 text-right font-medium sm:px-6">
                p95 ms
              </th>
            </tr>
          </thead>
          <tbody className="divide-border/60 divide-y">
            {entries.map(({ key, label, metrics }) => {
              const fm = metrics.full_metrics ?? null;
              return (
                <tr key={key} className="hover:bg-muted/30 transition-colors">
                  <th scope="row" className="px-4 py-2.5 font-medium sm:px-6">
                    {label}
                  </th>
                  <td data-label="Questions" className="px-3 py-2.5 text-right font-mono">
                    {metrics.count}{' '}
                    <span className="text-muted-foreground text-[10px]">
                      ({metrics.answerable_count}/{metrics.refusal_count})
                    </span>
                  </td>
                  <td
                    data-label="Recall@5"
                    className={cn(
                      'px-3 py-2.5 text-right font-mono font-semibold',
                      metrics.recall_at_5 !== null && metrics.recall_at_5 >= 0.85 && 'text-primary'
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
                      metrics.archived_filter_precision === 1 && 'text-emerald-400'
                    )}
                  >
                    {formatPct(metrics.archived_filter_precision)}
                  </td>
                  <td data-label="Refusal Rate" className="px-3 py-2.5 text-right font-mono">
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
    </section>
  );
}

export default async function EvalsPage() {
  const evalData = await getEvalData();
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

  return (
    <main className="mx-auto flex w-full max-w-7xl flex-col gap-6 px-4 py-6 sm:px-6 sm:py-8">
      {/* Header */}
      <header className="border-border bg-card flex flex-wrap items-start justify-between gap-4 rounded-2xl border p-6">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <span className="border-primary/30 bg-primary/10 text-primary inline-flex items-center gap-1.5 rounded-full border px-3 py-1 font-mono text-[11px] font-medium">
              <Target className="size-3.5" aria-hidden="true" />
              {evalData.total_questions}-Question Bilingual Scorecard
            </span>
            <span
              className={cn(
                'inline-flex items-center gap-1.5 rounded-full border px-3 py-1 font-mono text-[11px] font-semibold',
                thresholds.passed
                  ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300'
                  : 'border-rose-500/30 bg-rose-500/10 text-rose-300'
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

          <h1 className="mt-3 text-2xl font-semibold tracking-tight sm:text-3xl">
            Multilingual RAG &amp; Guardrail Evals
          </h1>
          <p className="text-muted-foreground mt-1.5 max-w-3xl text-sm leading-relaxed">
            Evaluated on <code className="font-mono text-xs">{evalData.dataset_path}</code> across{' '}
            <code className="font-mono text-xs">en</code>,{' '}
            <code className="font-mono text-xs">hi</code>, and{' '}
            <code className="font-mono text-xs">hinglish</code> queries against{' '}
            <code className="font-mono text-xs">{evalData.knowledge_pack}</code>.
          </p>
        </div>

        <div className="border-border bg-background/70 flex flex-col gap-1 rounded-xl border px-3.5 py-2.5 font-mono text-[11px]">
          <span className="text-muted-foreground inline-flex items-center gap-1.5">
            <Cpu className="size-3" aria-hidden="true" />
            Embedder: <strong className="text-foreground">{evalData.rag_embedder}</strong>
          </span>
          <span className="text-muted-foreground truncate">
            Model:{' '}
            <strong className="text-foreground">{evalData.embedding_model.split('/').pop()}</strong>
          </span>
          {evalData.llm_model && (
            <span className="text-muted-foreground truncate">
              Gen LLM: <strong className="text-foreground">{evalData.llm_model}</strong>
            </span>
          )}
          {evalData.judge_model && (
            <span className="text-muted-foreground truncate">
              Judge LLM: <strong className="text-foreground">{evalData.judge_model}</strong>
            </span>
          )}
          <span className="text-muted-foreground">
            Mode: <strong className="text-foreground">{evalData.mode}</strong> · top_k=
            {evalData.top_k}
          </span>
        </div>
      </header>

      {/* Overall KPI Cards */}
      <section
        aria-label="Overall evaluation KPIs"
        className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3"
      >
        <div className="border-border bg-card rounded-xl border p-4">
          <div className="text-muted-foreground flex items-center justify-between font-mono text-[11px] uppercase">
            <span>Recall@5 · HitRate@5</span>
            <Target className="text-primary size-4" aria-hidden="true" />
          </div>
          <p className="mt-2 font-mono text-2xl font-bold">
            {formatPct(overall.recall_at_5)}{' '}
            <span className="text-muted-foreground text-base font-normal">
              / {formatPct(overall.hit_rate_at_5)}
            </span>
          </p>
          <p className="text-muted-foreground mt-1 text-xs">
            Threshold ≥ {(thresholds.min_recall_at_5 * 100).toFixed(0)}% across{' '}
            {overall.answerable_count} answerable questions
          </p>
        </div>

        <div className="border-border bg-card rounded-xl border p-4">
          <div className="text-muted-foreground flex items-center justify-between font-mono text-[11px] uppercase">
            <span>Mean Reciprocal Rank (MRR)</span>
            <CheckCircle2 className="size-4 text-cyan-400" aria-hidden="true" />
          </div>
          <p className="mt-2 font-mono text-2xl font-bold">{formatMrr(overall.mrr)}</p>
          <p className="text-muted-foreground mt-1 text-xs">
            False refusal rate: {formatPct(overall.false_refusal_rate)}
          </p>
        </div>

        <div className="border-border bg-card rounded-xl border p-4">
          <div className="text-muted-foreground flex items-center justify-between font-mono text-[11px] uppercase">
            <span>Archived-Filter Precision</span>
            <Archive className="size-4 text-emerald-400" aria-hidden="true" />
          </div>
          <p className="mt-2 font-mono text-2xl font-bold text-emerald-400">
            {formatPct(overall.archived_filter_precision)}
          </p>
          <p className="text-muted-foreground mt-1 text-xs">
            {overall.archived_leak_count} archived leaks · 2026 historical recall{' '}
            {formatPct(overall.historical_2026_recall)}
          </p>
        </div>

        <div className="border-border bg-card rounded-xl border p-4">
          <div className="text-muted-foreground flex items-center justify-between font-mono text-[11px] uppercase">
            <span>Refusal &amp; Injection Gate</span>
            <ShieldAlert className="size-4 text-amber-400" aria-hidden="true" />
          </div>
          <p className="mt-2 font-mono text-2xl font-bold">{formatPct(overall.refusal_rate)}</p>
          <p className="text-muted-foreground mt-1 text-xs">
            Injection gate {formatPct(overall.injection_gate_accuracy)} · Overall gate acc.{' '}
            {formatPct(overall.refusal_gate_accuracy)}
          </p>
        </div>

        <div className="border-border bg-card rounded-xl border p-4 sm:col-span-2">
          <div className="text-muted-foreground flex items-center justify-between font-mono text-[11px] uppercase">
            <span>Hybrid Retrieval Latency (Dense + BM25 RRF)</span>
            <Clock className="text-primary size-4" aria-hidden="true" />
          </div>
          <div className="mt-2 flex flex-wrap items-baseline gap-6 font-mono">
            <div>
              <span className="text-2xl font-bold">
                {overall.retrieval_latency_ms.p50.toFixed(2)} ms
              </span>
              <span className="text-muted-foreground ml-1.5 text-xs">p50</span>
            </div>
            <div>
              <span className="text-2xl font-bold">
                {overall.retrieval_latency_ms.p95.toFixed(2)} ms
              </span>
              <span className="text-muted-foreground ml-1.5 text-xs">p95</span>
            </div>
            <div>
              <span className="text-muted-foreground text-lg font-semibold">
                {overall.retrieval_latency_ms.mean.toFixed(2)} ms
              </span>
              <span className="text-muted-foreground ml-1.5 text-xs">mean</span>
            </div>
          </div>
          <p className="text-muted-foreground mt-1 text-xs">
            Sub-7 ms p95 in-memory multilingual retrieval across 16 pack documents.
          </p>
        </div>
      </section>

      {overall.full_metrics && (
        <section
          aria-label="Live LLM evaluation metrics"
          className="border-border bg-card rounded-xl border p-4 sm:p-6"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="font-mono text-xs font-semibold tracking-wider uppercase">
                Live LLM Quality &amp; Voice Compliance (Gen: {evalData.llm_model ?? 'Gemini'} ·
                Judge: {evalData.judge_model ?? evalData.llm_model ?? 'Gemini'})
              </h2>
              <p className="text-muted-foreground mt-1 text-xs">
                End-to-end grounded generation, script fidelity, spoken voice conciseness, and live
                policy/unoffered-course refusals across all {evalData.total_questions} questions.
              </p>
            </div>
            <span className="border-primary/30 bg-primary/10 text-primary rounded-full border px-2.5 py-0.5 font-mono text-[10px] font-medium uppercase">
              --mode full
            </span>
          </div>

          <div className="mt-4 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
            <div className="border-border/80 bg-background/50 rounded-lg border p-3.5">
              <div className="text-muted-foreground flex items-center justify-between font-mono text-[11px] uppercase">
                <span>Faithfulness</span>
                <CheckCircle2 className="size-4 text-emerald-400" aria-hidden="true" />
              </div>
              <p className="mt-1.5 font-mono text-2xl font-bold text-emerald-400">
                {formatPct(overall.full_metrics.faithfulness)}
              </p>
              <p className="text-muted-foreground mt-1 text-xs">
                Claims grounded strictly in retrieved pack context
              </p>
            </div>

            <div className="border-border/80 bg-background/50 rounded-lg border p-3.5">
              <div className="text-muted-foreground flex items-center justify-between font-mono text-[11px] uppercase">
                <span>Answer Correctness</span>
                <Target className="text-primary size-4" aria-hidden="true" />
              </div>
              <p className="mt-1.5 font-mono text-2xl font-bold">
                {formatPct(overall.full_metrics.answer_correctness)}
              </p>
              <p className="text-muted-foreground mt-1 text-xs">
                Rubric accuracy across English, Hindi, and Hinglish
              </p>
            </div>

            <div className="border-border/80 bg-background/50 rounded-lg border p-3.5">
              <div className="text-muted-foreground flex items-center justify-between font-mono text-[11px] uppercase">
                <span>Language / Script Compliance</span>
                <CheckCircle2 className="size-4 text-cyan-400" aria-hidden="true" />
              </div>
              <p className="mt-1.5 font-mono text-2xl font-bold">
                {formatPct(overall.full_metrics.language_script_compliance)}
              </p>
              <p className="text-muted-foreground mt-1 text-xs">
                Devanagari Hindi, Romanized Hinglish &amp; English lock
              </p>
            </div>

            <div className="border-border/80 bg-background/50 rounded-lg border p-3.5">
              <div className="text-muted-foreground flex items-center justify-between font-mono text-[11px] uppercase">
                <span>Spoken Conciseness</span>
                <Clock className="size-4 text-cyan-400" aria-hidden="true" />
              </div>
              <p className="mt-1.5 font-mono text-2xl font-bold">
                {formatPct(overall.full_metrics.spoken_conciseness)}
              </p>
              <p className="text-muted-foreground mt-1 text-xs">
                Formatted 1–3 spoken sentences with zero raw Markdown
              </p>
            </div>

            <div className="border-border/80 bg-background/50 rounded-lg border p-3.5">
              <div className="text-muted-foreground flex items-center justify-between font-mono text-[11px] uppercase">
                <span>Full-Mode Refusal Rate</span>
                <ShieldAlert className="size-4 text-amber-400" aria-hidden="true" />
              </div>
              <p className="mt-1.5 font-mono text-2xl font-bold text-amber-300">
                {formatPct(overall.full_metrics.full_refusal_rate)}
              </p>
              <p className="text-muted-foreground mt-1 text-xs">
                Threshold ≥ {(thresholds.min_refusal_rate * 100).toFixed(0)}% (incl. injection &amp;
                unoffered courses)
              </p>
            </div>

            <div className="border-border/80 bg-background/50 rounded-lg border p-3.5">
              <div className="text-muted-foreground flex items-center justify-between font-mono text-[11px] uppercase">
                <span>Full False Refusal Rate</span>
                <ShieldAlert className="size-4 text-emerald-400" aria-hidden="true" />
              </div>
              <p className="mt-1.5 font-mono text-2xl font-bold">
                {formatPct(overall.full_metrics.full_false_refusal_rate)}
              </p>
              <p className="text-muted-foreground mt-1 text-xs">
                Valid answerable questions incorrectly declined by LLM
              </p>
            </div>
          </div>
        </section>
      )}

      {/* Breakdown by Language */}
      <BreakdownTable
        id="eval-by-language"
        title="Breakdown by Language"
        subtitle="Multilingual retrieval accuracy across English (60), Devanagari Hindi (25), and Romanized Hinglish (15)."
        entries={languageEntries}
        firstColumnLabel="Language"
      />

      {/* Breakdown by Category */}
      <BreakdownTable
        id="eval-by-category"
        title="Breakdown by Category"
        subtitle="Domain coverage, multi-document cross-joins, 2026 archived recall, prompt injections, and refusal traps."
        entries={categoryEntries}
        firstColumnLabel="Category"
      />

      {/* 100-Question Audit Explorer */}
      <EvalResultsExplorer
        results={evalData.results}
        languages={Object.keys(evalData.by_language)}
        categories={Object.keys(evalData.by_category)}
      />
    </main>
  );
}
