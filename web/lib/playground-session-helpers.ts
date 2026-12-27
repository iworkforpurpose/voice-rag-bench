import type { SamplePrompt } from '@/lib/playground-types';

export interface ClipboardLike {
  writeText?: (text: string) => Promise<void>;
}

export interface ChatOpenStateInput {
  isControlled: boolean;
  isChatOpenProp?: boolean;
  isChatOpenUncontrolled: boolean;
}

export interface ChatInputStateInput {
  isChatOpen: boolean;
  isAgentConnected: boolean;
  isSending: boolean;
  waitingPlaceholder?: string;
  readyPlaceholder?: string;
}

export interface ChatInputState {
  visible: boolean;
  disabled: boolean;
  placeholder: string;
}

/** Copy text safely; returns false instead of throwing when clipboard access is unavailable or denied. */
export async function copyTextSafely(
  text: string,
  clipboard: ClipboardLike | undefined = typeof navigator !== 'undefined'
    ? navigator.clipboard
    : undefined
): Promise<boolean> {
  if (!clipboard || typeof clipboard.writeText !== 'function') {
    return false;
  }
  try {
    await clipboard.writeText(text);
    return true;
  } catch {
    return false;
  }
}

/** Resolve chat panel open state while respecting controlled vs uncontrolled ownership. */
export function resolveEffectiveChatOpen({
  isControlled,
  isChatOpenProp,
  isChatOpenUncontrolled,
}: ChatOpenStateInput): boolean {
  if (isControlled) {
    return Boolean(isChatOpenProp);
  }
  return isChatOpenUncontrolled;
}

/** Derive visibility, disabled state, and placeholder for the live chat composer. */
export function resolveChatInputState({
  isChatOpen,
  isAgentConnected,
  isSending,
  waitingPlaceholder = 'Waiting for voice agent to join...',
  readyPlaceholder = 'Type something...',
}: ChatInputStateInput): ChatInputState {
  return {
    visible: isChatOpen,
    disabled: !isChatOpen || !isAgentConnected || isSending,
    placeholder: isAgentConnected ? readyPlaceholder : waitingPlaceholder,
  };
}

/** Coordinate queued prompt auto-send only after the agent worker joins. */
export function createQueuedPromptCoordinator(delayMs = 450) {
  let sent = false;
  let timer: ReturnType<typeof setTimeout> | null = null;

  return {
    isSent: () => sent,
    reset: () => {
      sent = false;
      if (timer !== null) {
        clearTimeout(timer);
        timer = null;
      }
    },
    schedule(
      queuedPrompt: SamplePrompt | null,
      isAgentConnected: boolean,
      sendFn: (query: string) => Promise<unknown>,
      onConsumed: () => void,
      onError?: (err: unknown) => void
    ): () => void {
      if (!queuedPrompt || sent || !isAgentConnected) {
        return () => {};
      }
      const query = queuedPrompt.query;
      timer = setTimeout(() => {
        timer = null;
        if (sent) return;
        sent = true;
        void sendFn(query)
          .catch((err) => {
            sent = false;
            onError?.(err);
          })
          .finally(() => onConsumed());
      }, delayMs);
      return () => {
        if (timer !== null) {
          clearTimeout(timer);
          timer = null;
        }
      };
    },
  };
}
