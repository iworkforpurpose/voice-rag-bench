import { existsSync } from 'node:fs';
import { registerHooks } from 'node:module';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const webRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const SOURCE_EXTENSIONS = ['.ts', '.tsx', '.js', '.mjs'];

registerHooks({
  resolve(specifier, context, nextResolve) {
    if (context.parentURL?.includes('/node_modules/')) {
      return nextResolve(specifier, context);
    }

    if (specifier === 'next/server') {
      return nextResolve('next/server.js', context);
    }

    if (specifier.startsWith('@/')) {
      const base = path.join(webRoot, specifier.slice(2));
      for (const ext of [...SOURCE_EXTENSIONS, '/index.ts', '/index.tsx']) {
        if (existsSync(base + ext)) {
          return nextResolve(pathToFileURL(base + ext).href, context);
        }
      }
    }

    if (specifier.startsWith('.') && context.parentURL?.startsWith('file:')) {
      const parentDir = path.dirname(fileURLToPath(context.parentURL));
      const target = path.resolve(parentDir, specifier);
      if (!existsSync(target)) {
        for (const ext of SOURCE_EXTENSIONS) {
          if (existsSync(target + ext)) {
            return nextResolve(pathToFileURL(target + ext).href, context);
          }
        }
      }
    }

    return nextResolve(specifier, context);
  },
});
