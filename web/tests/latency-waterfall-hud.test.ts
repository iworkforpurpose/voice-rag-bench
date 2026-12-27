import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import assert from 'node:assert/strict';
import test from 'node:test';
import { LatencyWaterfallHud } from '@/components/playground/latency-waterfall-hud';
import type { TurnTelemetryPayload } from '@/lib/playground-types';

test('LatencyWaterfallHud renders Cache Hit ($0 LLM/TTS) badge when cache_hit is true', () => {
  const cachedTurn: TurnTelemetryPayload = {
    turn_id: 'cache-sc-abc123',
    eot_ms: 0,
    asr_ms: 110.5,
    rag_ms: 4.2,
    llm_ttft_ms: 0,
    tts_ttfb_ms: 1.8,
    e2e_ms: 116.5,
    estimated_cost_usd: 0.0003,
    provider_stack: {
      stt: 'deepgram-nova-3-multi',
      runtime: 'livekit-cloud',
      cache: 'semantic-audio-cache',
    },
    cache_hit: true,
  };

  const html = renderToStaticMarkup(
    React.createElement(LatencyWaterfallHud, {
      latestTurn: cachedTurn,
      turnCount: 1,
      totalCostUsd: 0.0003,
      elapsedSeconds: 12,
    })
  );

  assert.match(html, /Cache Hit \(\$0 LLM\/TTS\)/);
  assert.match(html, /116\.5 ms/);
  assert.match(html, /cache:semantic-audio-cache/);
});

test('LatencyWaterfallHud omits Cache Hit badge when cache_hit is false or omitted', () => {
  const liveTurnWithFalse: TurnTelemetryPayload = {
    turn_id: 'turn-0001',
    eot_ms: 120,
    asr_ms: 95,
    rag_ms: 8.5,
    llm_ttft_ms: 210,
    tts_ttfb_ms: 165,
    e2e_ms: 598.5,
    estimated_cost_usd: 0.0018,
    provider_stack: {
      stt: 'deepgram-nova-3-multi',
      llm: 'gemini-flash',
      tts: 'elevenlabs-v4-turbo',
      runtime: 'livekit-cloud',
    },
    cache_hit: false,
  };

  const htmlFalse = renderToStaticMarkup(
    React.createElement(LatencyWaterfallHud, {
      latestTurn: liveTurnWithFalse,
      turnCount: 1,
      totalCostUsd: 0.0018,
      elapsedSeconds: 10,
    })
  );
  assert.doesNotMatch(htmlFalse, /Cache Hit \(\$0 LLM\/TTS\)/);
  assert.match(htmlFalse, /598\.5 ms/);

  const legacyTurnWithoutField = {
    turn_id: 'turn-legacy',
    eot_ms: 100,
    asr_ms: 80,
    rag_ms: 5,
    llm_ttft_ms: 190,
    tts_ttfb_ms: 150,
    e2e_ms: 525,
    estimated_cost_usd: 0.0015,
    provider_stack: {
      llm: 'gemini-flash',
    },
  } as TurnTelemetryPayload;

  const htmlLegacy = renderToStaticMarkup(
    React.createElement(LatencyWaterfallHud, {
      latestTurn: legacyTurnWithoutField,
      turnCount: 2,
      totalCostUsd: 0.0033,
      elapsedSeconds: 25,
    })
  );
  assert.doesNotMatch(htmlLegacy, /Cache Hit \(\$0 LLM\/TTS\)/);
  assert.match(htmlLegacy, /525\.0 ms/);
});
