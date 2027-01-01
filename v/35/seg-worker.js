/* pemisahan objek di luar layar utama supaya aplikasi tetap lancar.
   1) ISNet memberi tepi halus  2) D-FINE mengenali orang  3) bila perlu, MobileSAM memotong tiap orang untuk menutup lubang dan membuang benda lain */
importScripts('ort/ort.wasm.min.js');
let S=null,D=null;
const mkS=p=>ort.InferenceSession.create(p,{executionProviders:['wasm'],graphOptimizationLevel:'all'}),T=(t,d,s)=>new ort.Tensor(t,d,s);
/* benda yang wajar dibawa atau dipakai orang di foto */
const WITH=new Set([1,3,15,16,17,24,25,26,27,28,32,36,37,38,39,41,63,67,73,77]);
async function detect(px){if(!D)D=await mkS('models/dfine_s.onnx');const N=640*640,d=new Uint8ClampedArray(px),f=new Float32Array(3*N);for(let i=0;i<N;i++){f[i]=d[i*4]/255;f[i+N]=d[i*4+1]/255;f[i+2*N]=d[i*4+2]/255}
  const o=await D.run({pixel_values:T('float32',f,[1,3,640,640])}),L=o.logits.data,B=o.pred_boxes.data,c=[];
  for(let q=0;q<300;q++){let b=-1e9,k=0;for(let j=0;j<80;j++)if(L[q*80+j]>b){b=L[q*80+j];k=j}const sc=1/(1+Math.exp(-b));if(sc<.42)continue;const x=B[q*4],y=B[q*4+1],w=B[q*4+2],h=B[q*4+3];c.push({sc,k,b:[Math.max(0,x-w/2),Math.max(0,y-h/2),Math.min(1,x+w/2),Math.min(1,y+h/2)]})}
  c.sort((a,b)=>b.sc-a.sc);const keep=[],iou=(a,b)=>{const i=Math.max(0,Math.min(a[2],b[2])-Math.max(a[0],b[0]))*Math.max(0,Math.min(a[3],b[3])-Math.max(a[1],b[1]));return i/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i)};
  for(const q of c)if(!keep.some(z=>z.k===q.k&&iou(z.b,q.b)>.6))keep.push(q);return keep}
const cover=(a,n,b)=>{let s=0,t=0;for(let y=b[1]*n|0;y<b[3]*n;y+=3)for(let x=b[0]*n|0;x<b[2]*n;x+=3){t++;if(a[y*n+x]>110)s++}return t?s/t:0};
/* lubang tertutup di dalam objek: latar yang tidak tersambung ke tepi foto */
function holes(a,n){const w=160,k=n/w,m=new Uint8Array(w*w),st=[];for(let y=0;y<w;y++)for(let x=0;x<w;x++)m[y*w+x]=a[((y+.5)*k|0)*n+((x+.5)*k|0)]>110?1:0;let ar=0;for(const v of m)ar+=v;for(let i=0;i<w;i++)for(const j of[i,(w-1)*w+i,i*w,i*w+w-1])if(!m[j]){m[j]=2;st.push(j)}
  while(st.length){const j=st.pop(),x=j%w,y=j/w|0;for(const[p,q]of[[1,0],[-1,0],[0,1],[0,-1]]){const X=x+p,Y=y+q;if(X<0||Y<0||X>=w||Y>=w)continue;const z=Y*w+X;if(!m[z]){m[z]=2;st.push(z)}}}let h=0;for(const v of m)if(!v)h++;return h/Math.max(1,ar)}
function clean(m,w,h){const g=8,W=Math.ceil(w/g),H=Math.ceil(h/g),c=new Uint8Array(W*H),L=new Int32Array(W*H),A=[0],st=[];for(let y=0;y<H;y++)for(let x=0;x<W;x++){let s=0,t=0;for(let j=y*g+1;j<Math.min(h,y*g+g);j+=2)for(let i=x*g+1;i<Math.min(w,x*g+g);i+=2){t++;if(m[j*w+i]>0)s++}c[y*W+x]=t&&s/t>.72?1:0}
  let n=0;for(let i=0;i<W*H;i++){if(!c[i]||L[i])continue;n++;let ar=0;L[i]=n;st.push(i);while(st.length){const j=st.pop(),x=j%W;ar++;for(const q of[x<W-1?j+1:-1,x?j-1:-1,j+W,j-W])if(q>=0&&q<W*H&&c[q]&&!L[q]){L[q]=n;st.push(q)}}A.push(ar)}
  const mx=Math.max(...A);if(!mx)return;for(let y=0;y<h;y++)for(let x=0;x<w;x++){const i=y*w+x;if(m[i]<=-3)continue;const X=x/g|0,Y=y/g|0;let ok=false;for(let b=-1;b<2&&!ok;b++)for(let a=-1;a<2;a++){const p=X+a,q=Y+b;if(p>=0&&q>=0&&p<W&&q<H&&L[q*W+p]&&A[L[q*W+p]]>mx*.06){ok=true;break}}if(!ok)m[i]=-9}}
async function people(a,n,det,sam){const all=await detect(det),P=all.filter(q=>q.k===0);if(!P.length)return null;const tall=Math.max(...P.map(q=>q.b[3]-q.b[1])),M=P.filter(q=>{const c=cover(a,n,q.b),h=(q.b[3]-q.b[1])/tall;return c>.26||(c>.06&&h>.6&&q.sc>.75)}).slice(0,14);if(!M.length)return null;
  const near=q=>M.some(z=>q.b[0]<z.b[2]&&q.b[2]>z.b[0]&&q.b[1]<z.b[3]&&q.b[3]>z.b[1]),W=all.filter(q=>WITH.has(q.k)&&near(q)&&cover(a,n,q.b)>.4).slice(0,8),boxes=[...M,...W].map(q=>q.b);
  const head=M.some(({b})=>{const w=b[2]-b[0],h=b[3]-b[1];return cover(a,n,[b[0]+w*.25,b[1]+h*.02,b[2]-w*.25,b[1]+h*.5])<.42});
  if(!sam||!(M.length>2||head||holes(a,n)>.012))return{boxes,u:null};
  const{rw,rh}=sam,d=new Uint8ClampedArray(sam.px),f=new Float32Array(rw*rh*3);for(let i=0,j=0;i<d.length;i+=4){f[j++]=d[i];f[j++]=d[i+1];f[j++]=d[i+2]}
  let E=null,C=null;try{E=await mkS('models/sam_encoder.onnx');const em=(await E.run({input_image:T('float32',f,[rh,rw,3])})).image_embeddings;await E.release();E=null;C=await mkS('models/sam_decoder.onnx');const u=new Uint8Array(n*n);
    for(const b of boxes){const o=await C.run({image_embeddings:em,point_coords:T('float32',new Float32Array([b[0]*rw,b[1]*rh,b[2]*rw,b[3]*rh]),[1,2,2]),point_labels:T('float32',new Float32Array([2,3]),[1,2]),mask_input:T('float32',new Float32Array(65536),[1,1,256,256]),has_mask_input:T('float32',new Float32Array([0]),[1]),orig_im_size:T('float32',new Float32Array([rh,rw]),[2])}),m=o.masks.data,sc=o.iou_predictions?o.iou_predictions.data[0]:1;if(sc<.7)continue;/* hanya bagian terbesar dari tiap orang, tanpa bintik */clean(m,rw,rh);
      for(let y=0;y<n;y++){const fy=Math.min(rh-1.001,Math.max(0,(y+.5)/n*rh-.5)),y0=fy|0,ty=fy-y0;for(let x=0;x<n;x++){const fx=Math.min(rw-1.001,Math.max(0,(x+.5)/n*rw-.5)),x0=fx|0,tx=fx-x0,i=y0*rw+x0,v=(m[i]*(1-tx)+m[i+1]*tx)*(1-ty)+(m[i+rw]*(1-tx)+m[i+rw+1]*tx)*ty;if(v>-3){const s=255/(1+Math.exp(-v*2)),j=y*n+x;if(s>u[j])u[j]=s}}}}
    return{boxes,u}}finally{try{E&&await E.release()}catch(_){}try{C&&await C.release()}catch(_){}}}
onmessage=async e=>{const{id,n,px,th,det,sam}=e.data;try{ort.env.wasm.wasmPaths=new URL('ort/',location.href).href;ort.env.wasm.numThreads=self.crossOriginIsolated?th:1;
  if(!S)S=await mkS('models/isnet_quint8.onnx');
  const N=n*n,d=new Uint8ClampedArray(px),f=new Float32Array(3*N);for(let i=0;i<N;i++){f[i]=(d[i*4]-128)/256;f[i+N]=(d[i*4+1]-128)/256;f[i+2*N]=(d[i*4+2]-128)/256}
  const o=await S.run({[S.inputNames[0]]:T('float32',f,[1,3,n,n])}),y=o[S.outputNames[0]].data;let mn=1e9,mx=-1e9;for(let i=0;i<N;i++){if(y[i]<mn)mn=y[i];if(y[i]>mx)mx=y[i]}
  const a=new Uint8Array(N);for(let i=0;i<N;i++){const v=((y[i]-mn)/(mx-mn+1e-6)-.12)/.7;a[i]=v<=0?0:v>=1?255:v*255}
  let r=null;if(det)try{r=await people(a,n,det,sam)}catch(err){console.warn(err)}
  postMessage({id,a:a.buffer,u:r&&r.u?r.u.buffer:null,boxes:r?r.boxes:null},[a.buffer])}catch(err){postMessage({id,err:String(err)})}};
