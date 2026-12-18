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
// In these two back-hair planes the flower and ribbon outlines formed disconnected
// islands. The accessory planes already have their own copy of the outline.
function keepStrand(l) {
 const {w,h,p}=l, used=new Uint8Array(w*h), q=new Int32Array(w*h);
 let best=null;
 for(let i=0;i<w*h;i++){
   if(used[i]||p[4*i+3]<64)continue;
   q[0]=i; used[i]=1;
   let tail=1;
   for(let j=0;j<tail;j++){
     const n=q[j],x=n%w, y=Math.floor(n/w);
     for(let yy=Math.max(0,y-1);yy<=Math.min(y+1,h-1);yy++){
       for(let xx=Math.max(0,x-1);xx<=Math.min(x+1,w-1);xx++){
         const k=yy*w+xx;
         if(!used[k] && p[4*k+3]>=64){q[tail++]=k; used[k]=1}
       }
     }
   }
   if(!best||tail>best.length)best=q.slice(0,tail);
 }
 if (!best || best.length<120000)throw Error('Unexpected strand '+l.name);
 used.fill(0);
 for(const i of best){
   used[i]=1;
   for(const n of [i-1,i+1,i-w,i+w])if(n>=0&&n<w*h && p[4*n+3]<64)used[n]=1;
 }
 for(let i=0;i<w*h;i++)if(!used[i])p[4*i+3]=0;
}
// Edge support for turns. Only fill transparent texels beneath intact artwork.
function behind(l,x,y,coverage,source,j,light=1){
 if(coverage<=0)return;
 const i=l.at(x,y),A=l.p[i+3]/255,B=coverage*(1-A);
 if(B>0 && source.p[j+3]>224){
   for(let c=0;c<3;c++)l.p[i+c]=Math.min(255,Math.round((l.p[i+c]*A+source.p[j+c]*light*B)/(A+B)));
   l.p[i+3]=Math.round(255*(A+B));
 }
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
 // The shoulders carry outlines from locks which swing away from the torso.
 // Keep the outside shoulder line and the strap. Blend across the locking seam
 // only where the art supplies skin on both sides of the upper seam.
 const torso=await load(37);
 const shoulderBlur=await sharp(torso.p,{raw:{width:torso.w,height:torso.h,channels:4}}).blur(24).raw().toBuffer();
 for(let y=torso.top;y<2590;y++)for(let x=1480;x<2780;x++){
   const u=x<2140?x:4290-x;
   const band=smooth((u-1490)/86)*smooth((1940-u)/100)*smooth((2570-y)/135);
   if(!band)continue;
   const i=torso.at(x,y);
   let ridge=2259-.23*(u-1590)-.00105*Math.max(0,u-1730)**2;
   if(x>2140)ridge-=4;
   const fill=smooth((y-ridge+3)/5);
   const w=band*smooth((2470-y)/130);
   const src=torso.at(x,Math.max(y,Math.round(ridge)+42));
   for(let c=0;c<3;c++){
     const edge=[168,120,157][c], value=(.55*shoulderBlur[src+c]+.45*[251,218,230][c]);
     const front=(y-ridge<2.8)?edge:value;
     const dst=.89*front+.11*shoulderBlur[i+c];
     const blend=band*.90;
     const orig=torso.p[i+c]*(1-blend)+shoulderBlur[i+c]*blend;
     torso.p[i+c]=Math.round(orig*(1-w)+dst*w);
   }
   torso.p[i+3]=Math.round(torso.p[i+3]*(1-w)+fill*255*w);
 }
 await torso.save();
 const outer=await load(2);
 keepStrand(outer);
 await outer.save();
 // The rigid underpainting must not extend beyond the moving bow.
 for(let y=1090;y<2180;y++)for(let x=hair.left;x<1550;x++){
   const edge=1405-82*smooth((y-1190)/570)+77*smooth((y-1755)/290)+17*Math.sin(y*.008);
   const i=hair.at(x,y);
   hair.p[i+3]=Math.round(hair.p[i+3]*smooth((x-edge)/22));
 }

 // Extend the opaque hair behind the moving neck using a neighbouring interior patch.
 // Only change clearance under the normal silhouette. Retain all exposed strands.
 for(let y=1120;y<2322;y++)for(let x=1350;x<2820;x++){
   let dx=x-2142, r=632+113*smooth((y-1450)/520);
   let a=smooth((r-Math.abs(dx))/50)*smooth((y-1120)/160)*smooth((2270-y)/290);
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
  if(k===4)keepStrand(l);
  // Behind the bow, join the hanging lock to the underpainting with a
  // diagonal overlap that stays covered when the ribbon tilts away.
  if(k===4)for(let y=1520;y<2470;y++) {
    const a=smooth((y-1520)/765),edge=1459-370*a+18*Math.sin(.010*y);
    for(let x=1050;x<1760;x++){
      const u=(x-1550)*.47+1835+15*Math.sin(y*.005);
      const alpha=smooth((x-edge)/16)*smooth((1760-x)/110)*smooth((y-1520)/140)*smooth((2470-y)/230);
      behind(l,x,y,alpha,hair,hair.at(Math.round(u),Math.round(1360+(y-1520)*.33)),.92);
    }
  }
  for(let y=l.top;y<2660;y++) for(let x=l.left;x<l.left+l.w;x++){
    const u=x-2146, r=648+142*smooth((y-1760)/685);
    const a=smooth((r-Math.abs(u))/135)*smooth((y-1750)/155)*smooth((2660-y)/250);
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
 // Remove old collar and accessory-shaped holes from the moving back cap.
 // Sample an interior strip following the flow of the hair, never the face.
 for(let y=1300;y<2322;y++)for(let x=1226;x<2859;x++){
   const dx=x-2146, i=hair.at(x,y),a=smooth((y-1510)/300)*smooth((794-Math.abs(dx))/128);
   const j=hair.at(Math.round(2124+dx*.63+12*Math.sin((y+x*.05)*.008)),Math.round(1160+(y-1300)*.32));
   const w=a*smooth((y-1520)/295)*.95;
   if(hair.p[j+3]>230)for(let c=0;c<3;c++)
     hair.p[i+c]=Math.round(hair.p[i+c]*(1-w)+hair.p[j+c]*w*(.965-.096*smooth((y-1290)/800)));
   if(y>1920 && x<1480)hair.p[i+3]=Math.round(hair.p[i+3]*smooth((x-1340+35*Math.sin(y*.007))/60));
 }
 // Taper the cap where it overlaps the two hanging locks. A hard edge
 // here crosses the right shoulder during combined yaw, pitch and roll.
 for(let y=2060;y<hair.top+hair.h;y++)for(let x=hair.left;x<hair.left+hair.w;x++){
   const i=hair.at(x,y),fade=smooth((hair.top+hair.h-2-y)/218);
   hair.p[i+3]=Math.round(hair.p[i+3]*fade);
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
      const t=k===71?u:1-u;
      l.p[i+3]=Math.round(l.p[i+3]*smooth((t-.26)/.12)*smooth((1-t)/.11)*smooth((.62-v)/.2));
    }else if(k===85) {
      if(x<36 && y<141 && (y<61||y>86||x<24)) l.p[i+3]=0;
    }else if(k===86&&x>143&&y<146) l.p[i+3]=0;
   }
   if(k===63||k===69){
     // Repair short cracks inside a continuous upper lash. The ends stay tapered.
     const copy=Buffer.from(l.p);
     for(let y=2;y<l.h-2;y++)for(let x=1;x<l.w-1;x++){
       const i=4*(y*l.w+x),u=k===63?x/l.w:1-x/l.w;
       if(u<.08||u>.94||copy[i+3]>180)continue;
       function nearby(d){
         for(let s=1;s<=17;s++){
           const j=i+d*s*4;
           if(copy[j+3]>190&&copy[j]<172)return j;
         }
         return -1;
       }
       for (const dir of [1,l.w]) {
         const a=nearby(dir),b=nearby(-dir);
         if(a<0||b<0||Math.abs(a-b)>dir*4*21)continue;
         const t=(i-b)/(a-b);
         for(let c=0;c<3;c++)l.p[i+c]=Math.round(copy[a+c]*t+copy[b+c]*(1-t));
         l.p[i+3]=255;
         break;
       }
     }
   }
   await l.save();
 }
 fs.writeFileSync(path.join(out,'index.json'), JSON.stringify(index,null,1));
}
run().catch(e=>{console.error(e);process.exit(1)});
