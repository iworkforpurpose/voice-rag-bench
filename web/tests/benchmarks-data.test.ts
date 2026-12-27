import assert from 'node:assert/strict';
import test from 'node:test';
import { getBenchmarksData } from '@/lib/dashboard-data';

test('getBenchmarksData loads honest measured benchmarks and pricing-only unit economics', async () => {
  const data = await getBenchmarksData();
  assert.equal(data.schema_version, '2.0');
  assert.equal(data.mode, 'measured');
  assert.equal(data.measurement_boundary.synthetic_fallbacks_used, false);
  assert.equal(data.measurement_boundary.orchestrator_latency_delta_measured, false);
  assert.equal(data.framework_parity.orchestrator_latency_delta_measured, false);

  assert.ok(data.measured_latency !== null);
  assert.equal(data.measured_latency.ablation_a_pre_turn_vs_tool_call.sample_count, 15);
  assert.equal(data.measured_latency.ablation_b_elevenlabs_tts_ttfb.sample_count, 10);
  assert.equal(Object.keys(data.measured_latency.ablation_b_elevenlabs_tts_ttfb.models).length, 4);
  assert.equal(data.measured_latency.ablation_c_stt_accuracy_and_rag.sample_count, 15);

  assert.equal(data.unit_economics.kind, 'published_vendor_pricing_math_only');
  assert.equal(data.unit_economics.configurations.length, 8);
  for (const cfg of data.unit_economics.configurations) {
    assert.equal(cfg.measured_latency, null);
    assert.ok(cfg.cost_per_minute_usd > 0);
  }
  const novaV4Turbo = data.unit_economics.configurations.find(
    (c) => c.id === 'nova-3-multi__elevenlabs-v4-turbo'
  );
  assert.ok(novaV4Turbo);
  assert.equal(novaV4Turbo.cost_per_minute_usd, 0.05958);
  const fluxFlash = data.unit_economics.configurations.find(
    (c) => c.id === 'flux-multi__elevenlabs-flash-v2.5'
  );
  assert.ok(fluxFlash);
  assert.equal(fluxFlash.cost_per_minute_usd, 0.05818);
});
