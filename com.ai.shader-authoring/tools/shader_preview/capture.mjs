import { chromium } from 'playwright-core';
import { readFile, writeFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { join } from 'node:path';

const [input, output] = process.argv.slice(2);
const request = JSON.parse(await readFile(input, 'utf8'));
const origin = 'http://shader-preview.invalid/';
const modules = new Map([
  ['runtime.js', './runtime.js'], ['bindings.js', './bindings.js'], ['carriers.js', './carriers.js'],
  ['three.module.js', './node_modules/three/build/three.module.js'],
  ['three.core.js', './node_modules/three/build/three.core.js']
]);
const browser = await chromium.launch({
  executablePath: request.browser, headless: true,
  args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader']
});
try {
  const page = await browser.newPage({ serviceWorkers: 'block' });
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  page.on('console', event => {
    if (event.type() === 'error') errors.push(event.text());
  });
  // No server or arbitrary local file access. Only the pinned preview modules can load.
  await page.route('**/*', async route => {
    const url = route.request().url();
    if (url === origin) return route.fulfill({ contentType: 'text/html', body: '<!doctype html><title>Shader preview</title>' });
    const file = url.startsWith(origin) && modules.get(url.slice(origin.length));
    if (!file) return route.abort();
    return route.fulfill({ contentType: 'text/javascript', body: await readFile(new URL(file, import.meta.url)) });
  });
  await page.goto(origin);
  const metadata = await page.evaluate(async payload => {
    const { createPreview } = await import('./runtime.js');
    const preview = await createPreview(payload);
    window.capture = preview.capture;
    return preview.metadata;
  }, request);
  const frames = [];
  const count = request.samples.length + (request.baseline ? 1 : 0);
  for (let i = 0; i < count; i++) {
    const frame = await page.evaluate(index => window.capture(index), i);
    for (const key of ['image', 'difference']) {
      if (!frame[key]) continue;
      const bytes = Buffer.from(frame[key].split(',')[1], 'base64');
      const name = `${String(i).padStart(2, '0')}-${key}.png`;
      await writeFile(join(output, name), bytes, {flag: 'wx'});
      frame[key] = {path: name, sha256: createHash('sha256').update(bytes).digest('hex')};
    }
    frames.push(frame);
  }
  if (errors.length) throw new Error(errors.join('\n'));
  console.log(JSON.stringify({...metadata, chromium: browser.version(), frames}));
} finally {
  await browser.close();
}
