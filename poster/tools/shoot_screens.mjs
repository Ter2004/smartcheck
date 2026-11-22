// Screenshot poster/.build/screens/*.html (from render_screens.py) at phone size
// (390 x 760 CSS px, 3x) into poster/assets/<name>.png. Headless Chrome, no window.
//     node poster/tools/shoot_screens.mjs
import { spawn } from 'node:child_process';
import { readdirSync, writeFileSync, mkdirSync } from 'node:fs';
import { dirname, join, resolve, basename } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const CHROME = process.env.CHROME || 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const poster = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const screens = join(poster, '.build', 'screens');
const profile = join(poster, '.build', 'chrome-profile');
mkdirSync(profile, { recursive: true });
const port = 9800 + Math.floor(Math.random() * 300);
const chrome = spawn(CHROME, ['--headless=new', `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`,
  '--no-first-run', '--disable-gpu', '--allow-file-access-from-files', 'about:blank'], { stdio: 'ignore' });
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
await send('Page.enable');
await send('Emulation.setDeviceMetricsOverride', { width: 390, height: 760, deviceScaleFactor: 3, mobile: true });
for (const file of readdirSync(screens).filter(f => f.endsWith('.html')).sort()) {
  const l = loaded();
  await send('Page.navigate', { url: pathToFileURL(join(screens, file)).href });
  await Promise.race([l, sleep(10000)]); await sleep(1500);         // web fonts
  const shot = await send('Page.captureScreenshot', { format: 'png' });
  const out = join(poster, 'assets', basename(file, '.html') + '.png');
  writeFileSync(out, Buffer.from(shot.result.data, 'base64')); console.log('saved', out);
}
ws.close(); chrome.kill(); process.exit(0);
