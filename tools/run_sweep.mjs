// Headless Reynolds sweep: runs the in-page St(Re) sweep for each advection scheme and prints JSON.
// Usage (with the site served on :8596):  npm i playwright-core && node tools/run_sweep.mjs [maccormack,semi-lagrangian]
// Uses the locally installed Google Chrome. Simulated time uses a fixed step, so results don't depend on frame rate,
// but the grid width follows the canvas width (1400x900 viewport gives a 324x192 grid).
import { chromium } from 'playwright-core';
const schemes = (process.argv[2] || 'maccormack,semi-lagrangian').split(',');
const browser = await chromium.launch({ channel: 'chrome', headless: true, args: ['--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist'] });
const page = await browser.newPage({ viewport: { width: 1400, height: 900 } });
page.on('console', m => { if (m.type() === 'error') console.error('page error:', m.text()); });
await page.goto('http://localhost:8596/#tunnel');
await page.waitForTimeout(1500);
console.log(await page.evaluate(() => {
  const L = FlowLab.lab; const gl = document.querySelector('canvas').getContext('webgl2');
  const dbg = gl.getExtension('WEBGL_debug_renderer_info');
  return JSON.stringify({ W: L.W, H: L.H, D: L.D, U: L.U, renderer: dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : '?' });
}));
const t0 = Date.now();
for (const scheme of schemes) {
  await page.evaluate(s => { const L = FlowLab.lab; L.scheme = s; L.stepsPerFrame = 8; FlowLab.startSweep(); }, scheme);
  while (await page.evaluate(() => !!FlowLab.lab.sweep)) {
    await page.waitForTimeout(5000);
    const st = await page.evaluate(() => ({ t: FlowLab.lab.time.toFixed(0), Re: FlowLab.lab.Re, n: FlowLab.lab.results.length }));
    process.stderr.write(`[${((Date.now()-t0)/1000).toFixed(0)}s] ${scheme} simT=${st.t} Re=${st.Re} done=${st.n}\n`);
  }
}
const res = await page.evaluate(() => FlowLab.lab.results.map(r => ({ ...r, ref: FlowLab.roshko(r.Re) })));
console.log(JSON.stringify(res, null, 1));
await browser.close();
