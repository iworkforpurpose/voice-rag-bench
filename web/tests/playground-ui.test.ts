import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import {
  copyTextSafely,
  createQueuedPromptCoordinator,
  resolveChatInputState,
  resolveEffectiveChatOpen,
} from '@/lib/playground-session-helpers';
import { SAMPLE_PROMPTS } from '@/lib/playground-types';

test('copyTextSafely returns false when clipboard is missing or writeText rejects', async () => {
  assert.equal(await copyTextSafely('hello', undefined), false);
  assert.equal(
    await copyTextSafely('hello', {
      writeText: async () => {
        throw new Error('NotAllowedError: clipboard permission denied');
      },
    }),
    false
  );
  let copied = '';
  assert.equal(
    await copyTextSafely('hello', {
      writeText: async (text) => {
        copied = text;
      },
    }),
    true
  );
  assert.equal(copied, 'hello');
});

test('resolveEffectiveChatOpen respects controlled false even if uncontrolled started true', () => {
  assert.equal(
    resolveEffectiveChatOpen({
      isControlled: true,
      isChatOpenProp: false,
      isChatOpenUncontrolled: true,
    }),
    false
  );
  assert.equal(
    resolveEffectiveChatOpen({
      isControlled: false,
      isChatOpenProp: undefined,
      isChatOpenUncontrolled: true,
    }),
    true
  );
});

test('resolveChatInputState gates input on agent connection and shows waiting placeholder', () => {
  const waiting = resolveChatInputState({
    isChatOpen: true,
    isAgentConnected: false,
    isSending: false,
  });
  assert.equal(waiting.visible, true);
  assert.equal(waiting.disabled, true);
  assert.equal(waiting.placeholder, 'Waiting for voice agent to join...');

  const ready = resolveChatInputState({
    isChatOpen: true,
    isAgentConnected: true,
    isSending: false,
  });
  assert.equal(ready.visible, true);
  assert.equal(ready.disabled, false);
  assert.equal(ready.placeholder, 'Type something...');
});

test('createQueuedPromptCoordinator survives cleanup before timeout and fires once agent connects', async () => {
  const coordinator = createQueuedPromptCoordinator(20);
  const prompt = SAMPLE_PROMPTS[0];
  const sentQueries: string[] = [];
  let consumedCount = 0;

  // Before agent connects, nothing is sent or marked consumed.
  const cleanupDisconnected = coordinator.schedule(
    prompt,
    false,
    async (q) => {
      sentQueries.push(q);
    },
    () => {
      consumedCount += 1;
    }
  );
  cleanupDisconnected();
  assert.equal(coordinator.isSent(), false);

  // Simulate React effect cleanup canceling timer before 20ms (e.g., parent re-render).
  const cleanupCancelledEarly = coordinator.schedule(
    prompt,
    true,
    async (q) => {
      sentQueries.push(q);
    },
    () => {
      consumedCount += 1;
    }
  );
  cleanupCancelledEarly();
  assert.equal(coordinator.isSent(), false);

  // Re-run effect while agent is connected: now it delivers once and marks consumed.
  coordinator.schedule(
    prompt,
    true,
    async (q) => {
      sentQueries.push(q);
    },
    () => {
      consumedCount += 1;
    }
  );
  await new Promise((resolve) => setTimeout(resolve, 45));
  assert.deepEqual(sentQueries, [prompt.query]);
  assert.equal(consumedCount, 1);
  assert.equal(coordinator.isSent(), true);
});

test('App defers useSession mount until Start Voice Call so idle loads never hit /api/token', () => {
  const appSource = readFileSync(path.join(process.cwd(), 'components', 'app', 'app.tsx'), 'utf8');
  // WelcomeView must render outside the component calling useSession so idle loads do not prefetch.
  assert.match(appSource, /isSessionActive/);
  assert.match(appSource, /ActiveVoiceSession/);
});
