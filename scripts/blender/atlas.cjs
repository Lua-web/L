// Prepare the face UV and independently deformable eyelid patches from the registered v4_4x art.
const sharp=require('sharp'),fs=require('node:fs'),path=require('node:path');
const out=process.env.LUA_3D_WORK||'work/3d',src='output/v4_4x/Amane_Lua_cutout_4160x10880.png';
const clamp=n=>Math.max(0,Math.min(1,n)),s=n=>(n=clamp(n),n*n*(3-2*n));
const eyes=[
 ['R',32,187,380,239,'M52 340 L93 323 L79 298 L92 296 L142 248 Q206 218 312 227 L370 255 L386 326 L341 375 L170 411 L111 372 Z'],
 ['L',553,175,390,235,'M572 319 L606 215 Q766 196 844 239 L881 280 L923 315 L862 338 L783 391 L628 366 Z']
];
(async()=>{
 const crop={left:1350,top:650,width:1600,height:1550},raw={width:1600,height:1550,channels:4};
 const art=await sharp(src).extract(crop).ensureAlpha().raw().toBuffer();
 const face=Buffer.from(art);
 const skin=await sharp(path.join(process.env.RIG_WORK||'work','padded','pad_54.png')).blur(12).ensureAlpha().raw().toBuffer();
 for (const [side,l,t,w,h,d] of eyes){
   const mask=await sharp(Buffer.from('<svg xmlns="http://www.w3.org/2000/svg" width="'+w+'" height="'+h+'" viewBox="'+[l,t,w,h].join(' ')+'"><path fill="#fff" d="'+d+'"/></svg>')).blur(4).extractChannel(3).raw().toBuffer();
   const tex=Buffer.alloc(w*h*4);
   for(let i=0;i<w*h;i++){
     const x=l+i%w+1650,y=t+Math.floor(i/w)+1150,j=4*((y-crop.top)*1600+x-crop.left),k=4*((y-986)*981+x-1671);
     let a=mask[i]/255;
     for(let c=0;c<3;c++) {
       tex[4*i+c]=art[j+c];
       face[j+c]=Math.round(art[j+c]*(1-a)+(.52*skin[k+c]+.48*[255,231,239][c])*a);
     }
     tex[4*i+3]=mask[i];
   }
   await sharp(tex,{raw:{width:w,height:h,channels:4}}).png().toFile(path.join(out,'Eye_'+side+'.png'));
 }
 for(let i=0;i<1600*1550;i++){
   const x=i%1600+crop.left,y=Math.floor(i/1600)+crop.top;
   let r=Math.hypot((x-2145)/753,(y-1420)/847);
   const a=s((1-r)/.205)*s((2040-y)/120)*s((y-700)/180);
   const m=s((1-Math.hypot((x-2149)/119,(y-1747)/40))/.22);
   if(m>0)for(let c=0;c<3;c++)face[4*i+c]=Math.round(art[4*i+c]*(1-m)+skin[4*((y-986)*981+x-1671)+c]*m);
   face[i*4+3]=Math.round(face[i*4+3]*a);
 }
 await sharp(face,{raw}).png().toFile(path.join(out,'Face.png'));
 // Waist, high collar and bodice retain the fine gold trim from the original.
 const coat=await sharp(src).extract({left:1260,top:1980,width:1740,height:3060}).ensureAlpha().raw().toBuffer();
 for(let i=0;i<1740*3060;i++) {
    let x=i%1740+1260,y=Math.floor(i/1740)+1980;
    let width=270+263*s((y-2110)/590)-86*s((y-3090)/380)+327*s((y-3600)/710);
    const a=s((width-Math.abs(x-2142))/127)*s((y-2030)/130)*s((4970-y)/390);
    coat[4*i+3]=Math.round(coat[4*i+3]*a);
 }
 await sharp(coat,{raw:{width:1740,height:3060,channels:4}}).png().toFile(path.join(out,'Dress.png'));
 fs.writeFileSync(path.join(out,'eyes.json'),JSON.stringify(eyes.map(a=>a.slice(0,5))));
})().catch(e=>{console.error(e);process.exit(1)});
