import { Public_Sans } from 'next/font/google';
import localFont from 'next/font/local';
import { ThemeProvider } from '@/components/app/theme-provider';
import { TopNav } from '@/components/app/top-nav';
import { cn } from '@/lib/shadcn/utils';
import '@/styles/globals.css';

const publicSans = Public_Sans({
  variable: '--font-public-sans',
  subsets: ['latin'],
});

const commitMono = localFont({
  display: 'swap',
  variable: '--font-commit-mono',
  src: [
    {
      path: '../fonts/CommitMono-400-Regular.otf',
      weight: '400',
      style: 'normal',
    },
    {
      path: '../fonts/CommitMono-700-Regular.otf',
      weight: '700',
      style: 'normal',
    },
    {
      path: '../fonts/CommitMono-400-Italic.otf',
      weight: '400',
      style: 'italic',
    },
    {
      path: '../fonts/CommitMono-700-Italic.otf',
      weight: '700',
      style: 'italic',
    },
  ],
});

interface RootLayoutProps {
  children: React.ReactNode;
}

export default function RootLayout({ children }: RootLayoutProps) {
  return (
    <html
      lang="en"
      suppressHydrationWarning
      className={cn(publicSans.variable, commitMono.variable, 'font-sans antialiased')}
    >
      <head>
        <title>voice-rag-bench | Real-Time Multilingual Voice RAG</title>
        <meta name="color-scheme" content="light dark" />
        <meta
          name="description"
          content="Domain-agnostic bilingual Voice RAG benchmarking platform comparing LiveKit Agents and Pipecat."
        />
      </head>
      <body className="min-h-svh overflow-x-hidden">
        <ThemeProvider
          attribute="class"
          defaultTheme="light"
          enableSystem={false}
          disableTransitionOnChange
        >
          <a href="#main-content" className="skip-link">
            Skip to main content
          </a>
          <div className="flex min-h-svh flex-col">
            <TopNav />
            <div id="main-content" tabIndex={-1} className="flex-1 outline-none">
              {children}
            </div>
          </div>
        </ThemeProvider>
      </body>
    </html>
  );
}
