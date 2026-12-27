'use client';

import { ErrorBanner } from '@/components/ui/async-states';

export default function Error({
  error,
  reset,
}: {
  error: Error & { digest?: string };
  reset: () => void;
}) {
  return (
    <main className="mx-auto w-full max-w-7xl px-4 py-8 sm:px-6">
      <ErrorBanner
        message={error.message || 'Unable to load evaluation scorecard.'}
        actionLabel="Retry"
        onAction={reset}
      />
    </main>
  );
}
