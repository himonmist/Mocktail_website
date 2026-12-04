// Phase 4 check: serves the site locally, clicks through all seven pours at
// three viewport sizes, screenshots each stop, and checks receipt + console.
// usage: node tools/check_site.js OUTDIR
const http = require('http'), fs = require('fs'), path = require('path');
const { chromium, devices } = require('playwright');
const ROOT = path.resolve(__dirname, '..');
const OUT = process.argv[2] || 'shots';
fs.mkdirSync(OUT, { recursive: true });
const TYPES = { '.html': 'text/html', '.mp4': 'video/mp4', '.jpg': 'image/jpeg', '.js': 'text/javascript' };

const server = http.createServer((req, res) => {
  const p = path.join(ROOT, decodeURIComponent(req.url.split('?')[0]).replace(/\/$/, '/index.html'));
  if (!p.startsWith(ROOT) || !fs.existsSync(p)) { res.writeHead(404); return res.end(); }
  const st = fs.statSync(p);
  res.writeHead(200, { 'Content-Type': TYPES[path.extname(p)] || 'application/octet-stream', 'Content-Length': st.size });
  fs.createReadStream(p).pipe(res);
});

(async () => {
  await new Promise(r => server.listen(0, r));
  const url = `http://localhost:${server.address().port}/`;
  const browser = await chromium.launch({ args: ['--autoplay-policy=no-user-gesture-required'] });
  // desktop sizes plus real phone emulation (isMobile honours the viewport meta and shrink-to-fit)
  const sizes = [[1440, 900], [1920, 1080], [390, 844, 'iPhone 13'], [412, 915, 'Pixel 7']];
  let failures = 0;
  for (const [w, h, dev] of sizes) {
    const ctx = await browser.newContext(dev ? { ...devices[dev] } : { viewport: { width: w, height: h }, deviceScaleFactor: 1 });
    const page = await ctx.newPage();
    const errors = [];
    page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
    page.on('pageerror', e => errors.push(String(e)));
    await page.goto(url);
    await page.waitForSelector('#loader.done', { timeout: 60000 });
    await page.waitForTimeout(900);
    const tag = dev ? dev.replace(' ', '') : `${w}x${h}`;
    const layout = await page.evaluate(() => ({ iw: innerWidth, sw: document.documentElement.scrollWidth }));
    const noZoom = !dev || layout.iw === w;
    // panels
    await page.click(dev ? '#menuBtn' : 'nav a[data-panel="menu"]');
    await page.waitForTimeout(800);
    await page.screenshot({ path: `${OUT}/${tag}_panel_menu.png` });
    await page.click('#tabs button[data-p="visit"]'); await page.waitForTimeout(500);
    await page.screenshot({ path: `${OUT}/${tag}_panel_visit.png` });
    await page.click('#close'); await page.waitForTimeout(800);
    await page.screenshot({ path: `${OUT}/${tag}_0_hero.png` });
    await page.click('#start');
    await page.waitForSelector('#chooser.on');
    await page.waitForTimeout(800);
    const picks = [0, 1, 0, 2, 0, 1, 0];     // vary the options
    const times = [];
    for (let i = 0; i < 7; i++) {
      const before = await page.evaluate(() => document.getElementById('vid').currentTime);
      await page.locator('#opts .opt').nth(picks[i]).click();
      await page.waitForFunction(() => !document.getElementById('chooser').classList.contains('busy'), null, { timeout: 20000 });
      await page.waitForTimeout(1200);
      const t = await page.evaluate(() => document.getElementById('vid').currentTime);
      times.push([before.toFixed(3), t.toFixed(3)]);
      await page.screenshot({ path: `${OUT}/${tag}_${i + 1}.png` });
    }
    await page.waitForSelector('#receipt.on');
    await page.waitForTimeout(1200);
    await page.screenshot({ path: `${OUT}/${tag}_8_receipt.png` });
    const lines = await page.$$eval('#lines li', ls => ls.map(l => l.textContent.replace(/\s+/g, ' ').trim()));
    const tot1 = await page.textContent('#rtotal');
    await page.click('#gsize button[data-v="1.5"]');
    const tot2 = await page.textContent('#rtotal');
    await page.click('#place');
    await page.waitForTimeout(700);
    const serving = await page.isVisible('#serving h3');
    const bag = await page.textContent('#bag');
    await page.screenshot({ path: `${OUT}/${tag}_9_serving.png` });
    await page.click('#bag'); await page.waitForTimeout(800);
    const bagLines = await page.$$eval('#bagbody .list li', l => l.length);
    await page.screenshot({ path: `${OUT}/${tag}_9b_bag.png` });
    await page.click('#close'); await page.waitForTimeout(800);
    // labels: overlap test (desktop only)
    const boxes = await page.$$eval('.lab .txt', els => els.map(e => { const r = e.getBoundingClientRect(); return [r.left, r.top, r.right, r.bottom]; }));
    let overlaps = 0;
    for (let a = 0; a < boxes.length; a++) for (let b = a + 1; b < boxes.length; b++) {
      const A = boxes[a], B = boxes[b];
      if (A[0] < B[2] && B[0] < A[2] && A[1] < B[3] && B[1] < A[3]) overlaps++;
    }
    // compose another
    await page.click('#again');
    await page.waitForTimeout(1600);
    const reset = await page.evaluate(() => ({ t: document.getElementById('vid').currentTime, labels: document.querySelectorAll('.lab').length, chooser: document.getElementById('chooser').classList.contains('on'), step: document.getElementById('stepno').textContent }));
    await page.screenshot({ path: `${OUT}/${tag}_10_again.png` });
    const diff = (parseFloat(tot2.slice(1)) - parseFloat(tot1.slice(1))).toFixed(2);
    const ok = noZoom && lines.length === 8 && diff === '1.50' && serving && bag.includes('1') && errors.length === 0 && reset.labels === 0 && reset.chooser && overlaps === 0 && bagLines === 1;
    if (!ok) failures++;
    console.log(JSON.stringify({ size: tag, layout, noZoom, bagLines, times, lines, tot1, tot2, tallAdds: diff, serving, bag, overlaps, reset, errors, ok }, null, 1));
    await ctx.close();
  }
  await browser.close(); server.close();
  process.exit(failures ? 1 : 0);
})().catch(e => { console.error(e); process.exit(2); });
