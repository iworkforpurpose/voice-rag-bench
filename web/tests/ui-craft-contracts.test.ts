import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import assert from 'node:assert/strict';
import test from 'node:test';
import { LiveUsageCapsule } from '@/components/app/live-usage-capsule';
import { WelcomeView } from '@/components/app/welcome-view';
import { BenchmarksWorkbench } from '@/components/benchmarks/benchmarks-workbench';
import { EvalsWorkbench } from '@/components/evals/evals-workbench';
import { CitationsPanel } from '@/components/playground/citations-panel';
import { LatencyWaterfallHud } from '@/components/playground/latency-waterfall-hud';
import { EmptyState, ErrorBanner, KpiStrip } from '@/components/ui/async-states';
import { getBenchmarksData, getEvalData } from '@/lib/dashboard-data';
import { SAMPLE_PROMPTS } from '@/lib/playground-types';

test('KpiStrip caps rendered items at 4 cards per row', () => {
  const html = renderToStaticMarkup(
    React.createElement(KpiStrip, {
      label: 'Test KPIs',
      items: [
        { id: '1', label: 'A', value: '1', detail: 'd1' },
        { id: '2', label: 'B', value: '2', detail: 'd2' },
        { id: '3', label: 'C', value: '3', detail: 'd3' },
        { id: '4', label: 'D', value: '4', detail: 'd4' },
        { id: '5', label: 'E', value: '5', detail: 'd5' },
      ],
    })
  );

  assert.match(html, />A<\/p>/);
  assert.match(html, />D<\/p>/);
  assert.doesNotMatch(html, />E<\/p>/);
});

test('ErrorBanner and EmptyState render role="alert" and next action', () => {
  const errHtml = renderToStaticMarkup(
    React.createElement(ErrorBanner, {
      message: 'Token endpoint unavailable',
      actionLabel: 'Retry',
      onAction: () => {},
    })
  );
  assert.match(errHtml, /role="alert"/);
  assert.match(errHtml, /Token endpoint unavailable/);
  assert.match(errHtml, />Retry</);

  const emptyHtml = renderToStaticMarkup(
    React.createElement(EmptyState, {
      title: 'No items',
      description: 'Reset your filters',
      actionLabel: 'Reset filters',
      onAction: () => {},
    })
  );
  assert.match(emptyHtml, /No items/);
  assert.match(emptyHtml, />Reset filters</);
});

test('WelcomeView renders sample prompts, error alert, and single primary Start Voice Call CTA without em dashes', () => {
  const html = renderToStaticMarkup(
    React.createElement(WelcomeView, {
      selectedPrompt: SAMPLE_PROMPTS[0],
      onSelectPrompt: () => {},
      startError: 'Rate limit exceeded',
      isStarting: false,
      onStartCall: () => {},
    })
  );

  assert.doesNotMatch(html, /\u2014/);
  assert.match(html, /Start Voice Call/);
  assert.match(html, /Queued to send automatically on connect/);
  assert.match(html, /role="alert"/);
  assert.match(html, /Rate limit exceeded/);
});

test('CitationsPanel handles idle, empty threshold, and populated states', () => {
  const idleHtml = renderToStaticMarkup(
    React.createElement(CitationsPanel, { latestCitations: null })
  );
  assert.match(idleHtml, /Awaiting grounded retrieval/);

  const emptyHtml = renderToStaticMarkup(
    React.createElement(CitationsPanel, {
      latestCitations: {
        query: 'Can PCU guarantee PR?',
        low_confidence: true,
        include_archived: false,
        latency_ms: 4.1,
        citations: [],
      },
    })
  );
  assert.match(emptyHtml, /Low Confidence/);
  assert.match(emptyHtml, /No verified chunks above threshold/);

  const populatedHtml = renderToStaticMarkup(
    React.createElement(CitationsPanel, {
      latestCitations: {
        query: '2027 fees',
        low_confidence: false,
        include_archived: true,
        latency_ms: 3.4,
        citations: [
          {
            doc_id: 'tuition_2027',
            title: '2027 Fee Schedule',
            section_heading: 'Postgraduate Tuition',
            source_url: 'https://example.edu/fees',
            effective_year: 2027,
            score: 0.042,
            snippet: 'Annual tuition is AUD 44,500.',
          },
        ],
      },
    })
  );
  assert.match(populatedHtml, /Archived 2026/);
  assert.match(populatedHtml, /RRF 0\.042/);
  assert.match(populatedHtml, /2027 Fee Schedule/);
});

test('LatencyWaterfallHud renders structured idle state prior to first turn', () => {
  const idleHtml = renderToStaticMarkup(
    React.createElement(LatencyWaterfallHud, {
      latestTurn: null,
      turnCount: 0,
      totalCostUsd: 0,
      elapsedSeconds: 0,
    })
  );
  assert.match(idleHtml, /Idle baseline/);
  assert.match(idleHtml, /0\.0 ms/);
  assert.match(idleHtml, /TTS TTFB/);
});

test('BenchmarksWorkbench and EvalsWorkbench render cleanly without em dashes', async () => {
  const [benchData, evalData] = await Promise.all([getBenchmarksData(), getEvalData()]);

  const benchHtml = renderToStaticMarkup(
    React.createElement(BenchmarksWorkbench, { data: benchData })
  );
  assert.match(benchHtml, /Live Voice Pipeline Benchmarks/);
  assert.doesNotMatch(benchHtml, /\u2014/);

  const evalsHtml = renderToStaticMarkup(React.createElement(EvalsWorkbench, { evalData }));
  assert.match(evalsHtml, /Multilingual RAG/);
  assert.doesNotMatch(evalsHtml, /\u2014/);
});

test('LiveUsageCapsule renders Swiss Lab idle capsule without em dashes', () => {
  const html = renderToStaticMarkup(React.createElement(LiveUsageCapsule));
  assert.match(html, /data-testid="live-usage-capsule"/);
  assert.match(html, /--.*live/);
  assert.match(html, /--.*users/);
  assert.match(html, /Active voice callers now/);
  assert.doesNotMatch(html, /\u2014/);
});
