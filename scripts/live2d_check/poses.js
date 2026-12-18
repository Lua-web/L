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
      function sample(x,y,z,m,open,right=open) {
        p.values.set(p.defaultValues);
        for (const [name,value] of Object.entries({ParamAngleX:x,ParamAngleY:y,ParamAngleZ:z,
          ParamMouthOpenY:m,ParamEyeLOpen:open,ParamEyeROpen:right})) {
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
      const layers = Object.fromEntries(['L','R'].map(side=>[side,
        ['Irides'+side,'Irides'+side+'2','Eyewhite'+side].map(n=>d.ids.indexOf('ArtMesh'+n))]));
      if (Object.values(layers).flat().some(i=>i<0))throw Error('Missing eye art');
      let closedMax=0,openMin=1;
      function checkEye(side,closed) {
        for(const i of layers[side]){
          const a=d.opacities[i];
          if (closed) closedMax=Math.max(closedMax,a);
          else openMin=Math.min(openMin,a);
        }
      }
      let combinations=0;
      const axis=[-30,-20,-10,0,10,20,30];
      for (const x of axis) for (const y of [-20,-10,0,10,20]) for(const z of axis) {
        combinations++;
        const [closed,n] = sample(x,y,z,0,1);
        const [open] = sample(x,y,z,1,1);
        const [half] = sample(x,y,z,.5,0);
        checkEye('L',true);checkEye('R',true);
        sample(x,y,z,.1,0,1);checkEye('L',true);checkEye('R',false);
        sample(x,y,z,.22,1,0);checkEye('L',false);checkEye('R',true);
        if (half[tip]>closed[tip]+1e-6 || half[tip]<open[tip]-1e-6)
          throw Error('Jaw moves backwards at '+[x,y,z]);
        const drop = (closed[tip]-open[tip])*unit;
        if (!x&&!y&&!z) frontDrop=drop;
        minDrop=Math.min(minDrop,drop);
        maxDrop=Math.max(maxDrop,drop);
        for(let i=0;i<n.length;i++)neckMove=Math.max(neckMove,Math.abs(n[i]-n0[i])*unit);
      }
      if (minDrop<=0 || neckMove<=1 || frontDrop<15 || frontDrop>31)
        throw Error('Check motion '+JSON.stringify({minDrop,maxDrop,frontDrop,neckMove}));
      if (closedMax>0.001 || openMin<.95) throw Error('Blink leakage '+[closedMax,openMin]);
      const mouth = d.ids.indexOf('ArtMeshMouthOpen');
      let prev=-1;
      for (let i=0;i<=20;i++) {
        sample(0,0,0,i/20,1);
        if(d.opacities[mouth]+1e-5<prev)throw Error('Mouth alpha reversed');
        prev=d.opacities[mouth];
      }
      return {headCombinations:combinations,closedEyeMaxOpacity:closedMax,openEyeMinOpacity:openMin, testedStates:count, chinDropPixels:{front:frontDrop,min:minDrop,max:maxDrop},
              largestNeckAxisOffsetPixels:neckMove};
    });
    // Drive each profile output independently to both endpoints in the actual MOC3.
    const mappings = await page.evaluate(async () => {
      const response = await fetch('/packaged/Amane_Lua.vtube.json');
      const {ParameterSettings} = await response.json();
      const core = model.internalModel.coreModel._model;
      const p = core.parameters, d = core.drawables;
      const changes = {};
      for (const setting of ParameterSettings) {
        const {OutputLive2D:id, OutputRangeLower:lo, OutputRangeUpper:hi} = setting;
        const i = p.ids.indexOf(id);
        if (i<0 || id in changes || !(p.minimumValues[i]<=lo && lo<hi && hi<=p.maximumValues[i]))
          throw Error('Missing, duplicate or invalid output: '+id);
        p.values.set(p.defaultValues);
        p.values[i]=lo;
        core.update();
        const vertices = d.vertexPositions.map(v=>v.slice()), alpha = d.opacities.slice();
        p.values[i]=hi;
        core.update();
        changes[id]=d.ids.filter((_,n)=>Math.abs(alpha[n]-d.opacities[n])>1e-4 ||
          vertices[n].some((v,k)=>Math.abs(v-d.vertexPositions[n][k])>1e-6)).length;
        if (!changes[id]) throw Error('No default pose response: '+id);
      }
      if (Object.keys(changes).length!==21) throw Error('Unexpected profile size');
      return changes;
    });
    const report = {core:info.core.toString(16),canvas:[info.ow,info.oh],textures:info.textures,
      parameters:info.params.length,drawables:info.drawables,parts:info.parts,physics:info.physics,...result,meshesChangedByOutput:mappings};
    console.log(report);
    fs.writeFileSync(process.argv[2]||'poses.json',JSON.stringify(report,null,2)+'\n');
  } finally { await browser.close(); }
})().catch(e=>{console.error(e);process.exitCode=1;});
