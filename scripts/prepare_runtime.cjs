// Layer bleed for the v4_4x texture atlas. Coordinates refer to the original 4160 x 10880 document.
const fs = require('node:fs'), path = require('node:path'), sharp = require('sharp');
const [src, jaw, out] = process.argv.slice(2);
const meta = JSON.parse(fs.readFileSync(path.join(src,'meta.json')));
fs.cpSync(jaw,out,{recursive:true});
const index = JSON.parse(fs.readFileSync(path.join(out,'index.json')));
const sat = x => Math.max(0,Math.min(1,x));
const smooth = x => (x=sat(x),x*x*(3-2*x));
async function load(k) {
 const [name,left,top,w,h]=meta[k];
 const p=await sharp(path.join(src,k+'.png')).ensureAlpha().raw().toBuffer();
 if(p.length!==w*h*4) throw Error(name);
 const raw = {width:w,height:h,channels:4};
 return {name,left,top,w,h,p,at:(x,y)=>((y-top)*w+(x-left))*4,
  save:async()=>{
   let file='pad_'+k+'.png';
   index[name]={file,left,top,ascii:'Amane_'+k};
   await sharp(p,{raw}).png().toFile(path.join(out,file));
  }};
}
async function run() {
 const f=await load(54),n=await load(38);
 if(f.name!=='얼굴'||n.name!=='목') throw Error('Unexpected v4_4x layer order');
 // Track the first dark subpixel along each jaw column. The line belongs only to the face.
 for(let x=1968;x<=2328;x++){
  let line=0;
  for(let y=1840;y<1955;y++){
   const i=f.at(x,y); if(f.p[i+3]>50&&f.p[i]<170) {line=y; break}
  }
  if(!line) continue;
  for(let y=line+5;y<f.top+f.h;y++)f.p[f.at(x,y)+3]=0;
  if(x>=1999 && x<2299)for(let y=line-5;y<line+9;y++){
    const i=n.at(x,y),j=n.at(x,line-6),l=n.at(x,line+10);
    const a=smooth((y-line+6)/16);
    for(let c=0;c<3;c++)n.p[i+c]=Math.round(n.p[j+c]*(1-a)+n.p[l+c]*a);
    n.p[i+3]=255;
  }
 }
 // Continue both edges of the neck into the hidden pole instead of retaining rectangular flanges.
 for(let y=1757;y<1910;y++){
  for(const [base,sign] of [[1996,-1],[2302,1]]){
   const x0=Math.round(base+sign*6*Math.min(1,(1900-y)/95));
   const alpha=smooth((1910-y)/30);
   for(let dx=-8;dx<90;dx++){
    const i=n.at(x0+sign*dx,y),j=n.at(base-sign*15,Math.max(y,1774));
    const edge=dx>=0&&dx<=3;
    for(let c=0;c<4;c++){
     const v=c===3?255*sat((4-dx)/2):(edge?[103,65,109][c]:n.p[j+c]);
     n.p[i+c]=Math.round(v*alpha+(1-alpha)*n.p[i+c]);
    }
   }
  }
 }
 // Keep the high frequency skin and nose outside the small eyelid travel zone.
 const blur=await sharp(f.p,{raw:{width:f.w,height:f.h,channels:4}}).blur(17).raw().toBuffer();
 for(let y=1150;y<1570;y++)for(let x=1740;x<2552;x++){
   let i=f.at(x,y), a=smooth((196-Math.abs(Math.abs(x-2146)-205))/57)*
        smooth((y-1150)/80)*smooth((1570-y)/70);
   if(f.p[i+3]>245) for(let c=0;c<3;c++)f.p[i+c]=Math.round(f.p[i+c]*(1-a)+blur[i+c]*a);
 }
 await f.save();await n.save();
 const hair=await load(9);
 // Extend the opaque hair behind the moving neck using a neighbouring interior patch.
 // Only change clearance under the normal silhouette. Retain all exposed strands.
 for(let y=1120;y<2322;y++)for(let x=1350;x<2820;x++){
   let dx=x-2142, r=595+145*smooth((y-1450)/520);
   let a=smooth((r-Math.abs(dx))/50)*smooth((y-1120)/160)*smooth((2180-y)/300);
   let i=hair.at(x,y),j=hair.at(Math.round(2140+dx*.52+10*Math.sin(y*.006)),Math.round(1300+(y-1120)*.32));
   if(a===0)continue;
   const A=hair.p[i+3]/255, B=a*(1-A);
   if(B>0) {
    for(let c=0;c<3;c++)hair.p[i+c]=Math.round((hair.p[i+c]*A+hair.p[j+c]*(.96-.14*smooth((y-1420)/600))*B)/(A+B));
    hair.p[i+3]=Math.round(255*(A+B));
   }
 }
 // Keep this backing inside the silhouette, on the two lower layers. It cannot cover
 // the existing rim of the hair in the reference pose.
 for (const k of [4,8]) {
  const l=await load(k);
  for(let y=l.top;y<2660;y++) for(let x=l.left;x<l.left+l.w;x++){
    const u=x-2146, r=565+202*smooth((y-1760)/685);
    const a=smooth((r-Math.abs(u))/135)*smooth((y-1750)/255)*smooth((2660-y)/250);
    if(!a)continue;
    const i=l.at(x,y),j=hair.at(Math.round(2142+u*.59+24*Math.sin(y*.004)),Math.round(1270+(y-1430)*.33));
    const A=l.p[i+3]/255,B=a*(1-A);
    if(B>0){
      for(let c=0;c<3;c++)l.p[i+c]=Math.round((l.p[i+c]*A+hair.p[j+c]*(.97-.07*smooth((y-1550)/560))*B)/(A+B));
      l.p[i+3]=Math.round(255*(A+B));
    }
  }
  await l.save();
 }
 await hair.save();
 // Remove stray iris edges and tufts on upper lashes, and detached fragments on the lid crease.
 for(const k of [63,64,69,70,71,72,85,86]){
   const l=await load(k);
   for(let y=0;y<l.h;y++)for(let x=0;x<l.w;x++){
    let i=4*(y*l.w+x), u=x/l.w, v=y/l.h;
    if(k===63||k===69) {
      if(k===69)u=1-u;
      if (u>.259&&u<.893&&v>.44+1.48*(u-.567)**2) l.p[i+3]=0;
    }else if(k===64||k===70) {
      if(k===70)u=1-u;
      if(Math.abs(v-(.57+1.45*(u-.49)**2))>.16||u<.09||l.p[i]<128)l.p[i+3]=0;
    }else if(k===71||k===72) {
      if((k===71&&u<.25)||(k===72&&u>.75)||v>.81||v<.07) l.p[i+3]=0;
    }else if(k===85) {
      if(x<36 && y<141 && (y<61||y>86||x<24)) l.p[i+3]=0;
    }else if(k===86&&x>143&&y<146) l.p[i+3]=0;
   }
   await l.save();
 }
 fs.writeFileSync(path.join(out,'index.json'), JSON.stringify(index,null,1));
}
run().catch(e=>{console.error(e);process.exit(1)});
