// node shoot.js plan.json outdir : renders each shot of the plan with the official Cubism Core
const { chromium } = require('playwright');
const fs = require('fs');
(async () => {
  const plan = JSON.parse(fs.readFileSync(process.argv[2]));
  const out = process.argv[3]; fs.mkdirSync(out, { recursive: true });
  const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const page = await browser.newPage({ viewport: { width: plan.w, height: plan.h } });
  const logs = []; page.on('console', m => logs.push(m.type() + ': ' + m.text())); page.on('pageerror', e => logs.push('pageerror: ' + e.message));
  await page.goto(`http://127.0.0.1:8765/viewer.html?w=${plan.w}&h=${plan.h}`);
  const info = await page.evaluate(u => window.load(u), plan.model);
  fs.writeFileSync(out + '/info.json', JSON.stringify(info, null, 1));
  console.log('core', info.core.toString(16), 'latestMoc', info.latestMoc, 'size', info.ow, info.oh, 'ppu', info.ppu, 'params', info.params.length, 'drawables', info.drawables, 'parts', info.parts, 'tex', info.textures, 'physics', info.physics, 'groups', info.groups.join(','));
  for (const s of plan.shots) {
    await page.evaluate(v => window.view(...v), s.view);
    if (s.live) { await page.evaluate(p => window.setLive(p), s.pose || {}); } else { await page.evaluate(p => window.setStatic(p), s.pose || {}); }
    if (s.expression) { const ok = await page.evaluate(e => window.expression(e), s.expression); if (!ok) throw Error('Failed to start '+s.expression); }
    if (s.motion) { const ok = await page.evaluate(g => window.motion(g), s.motion); if (!ok) throw Error('Failed to start '+s.motion); }
    const frames = s.frames || 1;
    for (let f = 0; f < frames; f++) {
      if (s.poseAt) { const p = s.poseAt[f]; if (p) await page.evaluate(p => window.setStatic(p), p); }
      await page.evaluate(([ms, n]) => window.step(ms, n), [s.ms || 33.33, f === 0 ? (s.settle || 1) : (s.every || 1)]);
      const name = frames > 1 ? `${s.name}_${String(f).padStart(4, '0')}.png` : `${s.name}.png`;
      await page.screenshot({ path: `${out}/${name}`, clip: { x: 0, y: 0, width: plan.w, height: plan.h } });
    }
  }
  if (plan.report) fs.writeFileSync(out + '/drawables.json', JSON.stringify(await page.evaluate(() => window.drawableReport())));
  fs.writeFileSync(out + '/console.log', logs.join('\n'));
  console.log('console lines', logs.length, logs.filter(l => /error|warn/i.test(l)).slice(0, 10).join('\n'));
  await browser.close();
})().catch(e => { console.error('FAIL', e); process.exit(1); });
