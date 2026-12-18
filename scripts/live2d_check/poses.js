// Read the packaged MOC3 via Core. Test the full joint grid, not just separate axes.
const { chromium } = require('playwright');
const fs = require('node:fs');
(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_PATH || undefined,
    args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--ignore-gpu-blocklist']
  });
  try {
    const page = await browser.newPage();
    await page.goto('http://127.0.0.1:8765/viewer.html?w=320&h=400');
    const info = await page.evaluate(() => window.load('/packaged/Amane_Lua.model3.json'));
    const result = await page.evaluate(() => {
      const core = model.internalModel.coreModel._model;
      const p = core.parameters, d = core.drawables;
      if (new Set(d.ids).size !== d.count || new Set(p.ids).size !== p.count)
        throw Error('Duplicate IDs');
      const face = d.ids.indexOf('ArtMeshFace');
      const neck = d.ids.indexOf('ArtMeshNeck');
      if (face < 0 || neck < 0) throw Error('Missing face or neck');
      const unit = model.internalModel.pixelsPerUnit;
      for (let i=0;i<d.count;i++) {
        if (d.textureIndices[i]<0 || d.textureIndices[i]>=model.textures.length ||
            d.indices[i].some(n => n >= d.vertexCounts[i]) || d.masks[i].some(n=>n<0||n>=d.count) ||
            !d.vertexUvs[i].every(Number.isFinite)) throw Error(d.ids[i]+' invalid texture, mask or triangle');
      }
      let count=0;
      function sample(x,y,z,m,open) {
        p.values.set(p.defaultValues);
        for (const [name,value] of Object.entries({ParamAngleX:x,ParamAngleY:y,ParamAngleZ:z,
          ParamMouthOpenY:m,ParamEyeLOpen:open,ParamEyeROpen:open})) {
          const key = p.ids.indexOf(name);
          if (key<0) throw Error('Missing '+name);
          p.values[key]=value;
        }
        core.update();
        if (!d.opacities.every(Number.isFinite) || !d.vertexPositions.every(v=>v.every(Number.isFinite)))
          throw Error('Nonfinite geometry');
        count++;
        return [d.vertexPositions[face].slice(),d.vertexPositions[neck].slice()];
      }
      const [f0,n0] = sample(0,0,0,0,1);
      let tip=1;
      for(let i=3;i<f0.length;i+=2) if (f0[i]<f0[tip]) tip=i;
      let minDrop=Infinity,maxDrop=-Infinity,frontDrop=0,neckMove=0;
      for (const x of [-30,0,30]) for (const y of [-20,0,20]) for(const z of [-30,0,30]) {
        const [closed,n] = sample(x,y,z,0,1);
        const [open] = sample(x,y,z,1,1);
        sample(x,y,z,.5,0);
        const drop = (closed[tip]-open[tip])*unit;
        if (!x&&!y&&!z) frontDrop=drop;
        minDrop=Math.min(minDrop,drop);
        maxDrop=Math.max(maxDrop,drop);
        for(let i=0;i<n.length;i++)neckMove=Math.max(neckMove,Math.abs(n[i]-n0[i])*unit);
      }
      if (minDrop<=0 || neckMove<=1 || frontDrop<15 || frontDrop>31)
        throw Error('Check motion '+JSON.stringify({minDrop,maxDrop,frontDrop,neckMove}));
      return {headCombinations:27, testedStates:count, chinDropPixels:{front:frontDrop,min:minDrop,max:maxDrop},
              largestNeckAxisOffsetPixels:neckMove};
    });
    const report = {core:info.core.toString(16),canvas:[info.ow,info.oh],textures:info.textures,
      parameters:info.params.length,drawables:info.drawables,parts:info.parts,physics:info.physics,...result};
    console.log(report);
    fs.writeFileSync(process.argv[2]||'poses.json',JSON.stringify(report,null,2)+'\n');
  } finally { await browser.close(); }
})().catch(e=>{console.error(e);process.exitCode=1;});
