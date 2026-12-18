// Encode the Photoshop merged preview of the visible rig planes. Individual planes stay unchanged.
const fs = require('node:fs'), path = require('node:path'), sharp = require('sharp');
const folder = process.argv[2];
const {width,height,layers} = JSON.parse(fs.readFileSync(path.join(folder,'layers.json')));
(async()=>{
  sharp.cache(false);
  sharp.concurrency(3);
  const pixels = await sharp({create:{width,height,channels:4,background:'#00000000'}})
    .composite(layers).raw().toBuffer();
  const plane = Buffer.alloc(width*height);
  for (let c=0;c<4;c++) {
    for (let i=0;i<plane.length;i++) {
      const a = pixels[i*4+3];
      plane[i] = c===3 ? a : Math.round(255 - (255 - pixels[i*4+c])*a/255);
    }
    fs.writeFileSync(path.join(folder,String(c)),plane);
  }
})().catch(e=>{console.error(e);process.exitCode=1;});
