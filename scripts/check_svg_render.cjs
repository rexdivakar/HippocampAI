#!/usr/bin/env node
/*
 * Render every public SVG asset in headless Chromium and fail on XML/rendering
 * errors, missing accessibility metadata, or zero-sized output.
 */
const fs = require('fs');
const path = require('path');
const { pathToFileURL } = require('url');
const { chromium } = require(
  path.join(__dirname, '..', 'frontend', 'node_modules', '@playwright', 'test')
);

const ROOT = path.resolve(__dirname, '..');
const ASSET_ROOT = path.join(ROOT, 'docs', 'assets');

function findSvgs(dir, out = []) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) findSvgs(full, out);
    else if (entry.isFile() && entry.name.toLowerCase().endsWith('.svg')) out.push(full);
  }
  return out;
}

(async () => {
  const files = findSvgs(ASSET_ROOT).sort();
  if (!files.length) {
    console.error('No SVG assets found under docs/assets');
    process.exit(1);
  }
  const browser = await chromium.launch();
  const errors = [];
  for (const file of files) {
    const rel = path.relative(ROOT, file);
    const page = await browser.newPage({ viewport: { width: 480, height: 900 } });
    const pageErrors = [];
    page.on('pageerror', (err) => pageErrors.push(err.message));
    try {
      await page.goto(pathToFileURL(file).href, { waitUntil: 'load', timeout: 30000 });
      const result = await page.evaluate(() => {
        const parserError = document.querySelector('parsererror');
        const svg = document.querySelector('svg');
        if (parserError) return { ok: false, reason: 'parsererror' };
        if (!svg) return { ok: false, reason: 'missing svg root' };
        const title = svg.querySelector('title');
        const desc = svg.querySelector('desc');
        const rect = svg.getBoundingClientRect();
        const hasRole = svg.getAttribute('role') === 'img';
        const viewBox = svg.getAttribute('viewBox') || '';
        const parts = viewBox.trim().split(/\s+/).map(Number);
        return {
          ok: true,
          role: hasRole,
          title: !!(title && title.textContent.trim()),
          desc: !!(desc && desc.textContent.trim()),
          labelled: !!svg.getAttribute('aria-labelledby'),
          width: rect.width,
          height: rect.height,
          viewBoxValid: parts.length === 4 && parts[2] > 0 && parts[3] > 0,
          textCount: svg.querySelectorAll('text').length,
        };
      });
      if (!result.ok) {
        errors.push(`${rel}: ${result.reason}`);
      } else {
        if (!result.role) errors.push(`${rel}: missing role="img"`);
        if (!result.title) errors.push(`${rel}: missing non-empty <title>`);
        if (!result.desc) errors.push(`${rel}: missing non-empty <desc>`);
        if (!result.labelled) errors.push(`${rel}: missing aria-labelledby`);
        if (!result.viewBoxValid) errors.push(`${rel}: invalid viewBox`);
        if (!(result.width > 0 && result.height > 0)) {
          errors.push(`${rel}: rendered with zero bounds (${result.width}x${result.height})`);
        }
        if (result.textCount === 0) errors.push(`${rel}: no text rendered`);
      }
      if (pageErrors.length) errors.push(`${rel}: page errors: ${pageErrors.join('; ')}`);
    } catch (err) {
      errors.push(`${rel}: render failed: ${err.message}`);
    } finally {
      await page.close();
    }
  }
  await browser.close();
  if (errors.length) {
    for (const error of errors) console.error(`SVG RENDER ERROR: ${error}`);
    process.exit(1);
  }
  console.log(`Validated ${files.length} public SVG assets in Chromium.`);
})();
