// node shoot.js MODEL_URL OUTDIR [port]: loads the VRM in headless Chromium with
// three.js + @pixiv/three-vrm and renders a few poses through the humanoid
// (normalized) bones.  viewer.html, node_modules (three, @pixiv/three-vrm) and
// the model must be served from http://127.0.0.1:PORT/.
const { chromium } = require('playwright');
const fs = require('fs');
const SHOTS = [
  { name: 'tpose_front', eye: [0, 0.85, 4.2], target: [0, 0.82, 0], pose: {} },
  { name: 'relaxed_front', eye: [0, 0.85, 4.2], target: [0, 0.82, 0],
    pose: { leftUpperArm: [0, 0, -1.1], rightUpperArm: [0, 0, 1.1], leftLowerArm: [0, -0.3, 0], rightLowerArm: [0, 0.3, 0] } },
  { name: 'relaxed_34', eye: [2.6, 1.0, 3.2], target: [0, 0.82, 0],
    pose: { leftUpperArm: [0, 0, -1.1], rightUpperArm: [0, 0, 1.1], head: [0, 0.35, 0], spine: [0, 0.1, 0] } },
  { name: 'back', eye: [0, 0.9, -4.2], target: [0, 0.82, 0],
    pose: { leftUpperArm: [0, 0, -1.1], rightUpperArm: [0, 0, 1.1] } },
  { name: 'wave_face', eye: [-0.35, 1.25, 1.7], target: [-0.1, 1.2, 0], fov: 32,
    pose: { leftUpperArm: [0, 0, -1.1], rightUpperArm: [0, 0, -0.45], rightLowerArm: [0, 0, -1.3],
            head: [0, -0.2, -0.12], neck: [0, 0, -0.05] } },
  { name: 'sit_legs', eye: [2.8, 0.7, 2.6], target: [0, 0.6, 0],
    pose: { leftUpperArm: [0, 0, -1.1], rightUpperArm: [0, 0, 1.1], leftUpperLeg: [-1.2, 0, 0], leftLowerLeg: [1.3, 0, 0] } },
];
(async () => {
  const [url, out, port = '8766'] = process.argv.slice(2);
  fs.mkdirSync(out, { recursive: true });
  const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const page = await browser.newPage({ viewport: { width: 720, height: 960 } });
  const logs = []; page.on('console', m => logs.push(m.type() + ': ' + m.text())); page.on('pageerror', e => logs.push('pageerror: ' + e.message));
  await page.goto(`http://127.0.0.1:${port}/viewer.html?w=720&h=960`);
  await page.waitForFunction(() => window.ready === true);
  const info = await page.evaluate(u => window.load(u), url);
  fs.writeFileSync(out + '/info.json', JSON.stringify(info, null, 1));
  console.log(JSON.stringify(info));
  for (const s of SHOTS) {
    await page.evaluate(p => window.pose(p), s.pose);
    await page.evaluate(([e, t, f]) => window.view(e, t, f), [s.eye, s.target, s.fov]);
    await page.evaluate(() => window.render());
    await page.screenshot({ path: `${out}/${s.name}.png` });
  }
  fs.writeFileSync(out + '/console.log', logs.join('\n'));
  console.log('console lines', logs.length, logs.filter(l => /error|warn/i.test(l)).slice(0, 10).join('\n'));
  await browser.close();
})().catch(e => { console.error('FAIL', e); process.exit(1); });
