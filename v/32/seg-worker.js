/* pemisahan objek di luar layar utama supaya aplikasi tetap lancar */
importScripts('ort/ort.wasm.min.js');
let S=null;
onmessage=async e=>{const{id,n,px,th}=e.data;try{ort.env.wasm.wasmPaths=new URL('ort/',location.href).href;ort.env.wasm.numThreads=self.crossOriginIsolated?th:1;
  if(!S)S=await ort.InferenceSession.create('models/isnet_quint8.onnx',{executionProviders:['wasm'],graphOptimizationLevel:'all'});
  const N=n*n,d=new Uint8ClampedArray(px),f=new Float32Array(3*N);for(let i=0;i<N;i++){f[i]=(d[i*4]-128)/256;f[i+N]=(d[i*4+1]-128)/256;f[i+2*N]=(d[i*4+2]-128)/256}
  const o=await S.run({[S.inputNames[0]]:new ort.Tensor('float32',f,[1,3,n,n])}),y=o[S.outputNames[0]].data;let mn=1e9,mx=-1e9;for(let i=0;i<N;i++){if(y[i]<mn)mn=y[i];if(y[i]>mx)mx=y[i]}
  const a=new Uint8Array(N);for(let i=0;i<N;i++){const v=((y[i]-mn)/(mx-mn+1e-6)-.12)/.7;a[i]=v<=0?0:v>=1?255:v*255}
  postMessage({id,a:a.buffer},[a.buffer])}catch(err){postMessage({id,err:String(err)})}};
