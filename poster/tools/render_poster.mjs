// Print a poster page to PDF (one page) with headless Chrome, after checking that nothing is
// cut off; also writes poster/.build/preview.png.
//     node poster/tools/render_poster.mjs                 -> poster.html    -> SmartCheck_poster_A0.pdf
//     node poster/tools/render_poster.mjs poster_A1.html  -> poster_A1.html -> SmartCheck_poster_A1.pdf
// The paper size comes from the page's `@page { size: W mm H mm }` (A0 841 x 1189, A1 594 x 841).
// The page is fixed to that size with overflow hidden, so content that does not fit
// would be cut silently: the script lists each card's free space and stops on overflow.
import { spawn } from 'node:child_process';
import { writeFileSync, mkdirSync, readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const CHROME = process.env.CHROME || 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const poster = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const build = join(poster, '.build');
mkdirSync(join(build, 'chrome-profile'), { recursive: true });
const page = process.argv[2] || 'poster.html';
const size = readFileSync(join(poster, page), 'utf8').match(/@page\s*\{\s*size:\s*([\d.]+)mm\s+([\d.]+)mm/);
if (!size) { console.log('no @page size in', page); process.exit(1); }
const [W, H] = [Number(size[1]), Number(size[2])];
const out = `SmartCheck_poster_${W === 841 ? 'A0' : W === 594 ? 'A1' : W + 'x' + H}.pdf`;
const port = 9500 + Math.floor(Math.random() * 300);
const chrome = spawn(CHROME, ['--headless=new', `--remote-debugging-port=${port}`, `--user-data-dir=${join(build, 'chrome-profile')}`,
  '--no-first-run', '--allow-file-access-from-files', 'about:blank'], { stdio: 'ignore' });
const sleep = ms => new Promise(r => setTimeout(r, ms));
let wsUrl;
for (let i = 0; i < 50 && !wsUrl; i++) {
  try { wsUrl = (await (await fetch(`http://127.0.0.1:${port}/json/list`)).json()).find(t => t.type === 'page')?.webSocketDebuggerUrl; } catch { }
  await sleep(200);
}
const ws = new WebSocket(wsUrl); await new Promise(r => ws.onopen = r);
let id = 0; const pending = new Map(); const waiters = [];
ws.onmessage = e => { const m = JSON.parse(e.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } else if (m.method) waiters.forEach(w => w(m)); };
const send = (method, params = {}) => new Promise(r => { const i = ++id; pending.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
const loaded = () => new Promise(r => { const w = m => { if (m.method === 'Page.loadEventFired') { waiters.splice(waiters.indexOf(w), 1); r(); } }; waiters.push(w); });
const evalJs = async expr => (await send('Runtime.evaluate', { expression: expr, awaitPromise: true, returnByValue: true })).result?.result?.value;

await send('Page.enable');
// The paper size at 96 CSS px per inch, the size the PDF page gets.
await send('Emulation.setDeviceMetricsOverride', { width: Math.round(W / 25.4 * 96), height: Math.round(H / 25.4 * 96), deviceScaleFactor: 1, mobile: false });
const l = loaded(); await send('Page.navigate', { url: pathToFileURL(join(poster, page)).href }); await Promise.race([l, sleep(20000)]);
console.log('fonts:', await evalJs(`document.fonts.ready.then(() => [...document.fonts].filter(f => f.status === 'loaded').map(f => f.family + ' ' + f.weight).join(', '))`));
await sleep(800);
const report = await evalJs(`(() => {
  const lines = [], cut = [];
  for (const el of document.querySelectorAll('main, .row, .col, .card, footer')) {
    if (el.scrollHeight > el.clientHeight + 1) cut.push((el.querySelector('h2')?.textContent.trim() || el.tagName) + ' (' + el.className + ') by ' + (el.scrollHeight - el.clientHeight) + ' px');
  }
  for (const card of document.querySelectorAll('.card')) {
    const r = card.getBoundingClientRect();
    // Lowest visible content; parts hidden on purpose (overflow: hidden crops) do not count.
    let last = 0;
    for (const c of card.querySelectorAll('*')) {
      const clip = c.parentElement.closest('.shot');
      last = Math.max(last, clip ? Math.min(c.getBoundingClientRect().bottom, clip.getBoundingClientRect().bottom) : c.getBoundingClientRect().bottom);
    }
    lines.push(card.querySelector('h2').textContent.trim().slice(0, 30) + ': free ' + Math.round(r.bottom - last) + ' px');
  }
  return {lines, cut, footer: Math.round(document.querySelector('footer').getBoundingClientRect().bottom), page: Math.round(document.body.getBoundingClientRect().height)};
})()`);
report.lines.forEach(line => console.log('  ' + line));
const shot = await send('Page.captureScreenshot', { format: 'png' });
writeFileSync(join(build, 'preview.png'), Buffer.from(shot.result.data, 'base64'));
if (report.cut.length || report.footer > report.page) {
  console.log('CUT OFF:', report.cut.join('; ') || `footer ends at ${report.footer} px of ${report.page}`);
  ws.close(); chrome.kill(); process.exit(1);
}
const pdf = await send('Page.printToPDF', { printBackground: true, preferCSSPageSize: true, displayHeaderFooter: false,
  marginTop: 0, marginBottom: 0, marginLeft: 0, marginRight: 0 });
writeFileSync(join(poster, out), Buffer.from(pdf.result.data, 'base64'));
console.log('saved', join(poster, out), 'and', join(build, 'preview.png'));
ws.close(); chrome.kill(); process.exit(0);
