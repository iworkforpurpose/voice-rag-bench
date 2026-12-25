import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const webRoot = path.resolve(__dirname, '..');
const repoDocsDir = path.resolve(webRoot, '..', 'docs');
const targetDataDir = path.join(webRoot, 'data');

const FILES = ['benchmarks.json', 'eval_latest.json'];

fs.mkdirSync(targetDataDir, { recursive: true });

for (const filename of FILES) {
  const sourcePath = path.join(repoDocsDir, filename);
  const destPath = path.join(targetDataDir, filename);

  if (fs.existsSync(sourcePath)) {
    fs.copyFileSync(sourcePath, destPath);
    console.log(`[sync-data] synced ${filename} -> web/data/${filename}`);
  } else if (fs.existsSync(destPath)) {
    console.log(`[sync-data] using committed web/data/${filename} (parent docs/ not present)`);
  } else {
    throw new Error(
      `[sync-data] missing both ${sourcePath} and ${destPath}; cannot build dashboards`
    );
  }
}
