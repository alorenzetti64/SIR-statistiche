/* PRESENTA — importazione fedele PDF: una pagina rasterizzata per slide. */
(function(){
'use strict';
let loading=null;
const sources=[
 'https://cdnjs.cloudflare.com/ajax/libs/pdf.js/4.10.38/pdf.min.mjs',
 'https://cdn.jsdelivr.net/npm/pdfjs-dist@4.10.38/build/pdf.min.mjs'
];
async function engine(){
 if(!loading)loading=(async()=>{
   let last;
   for(const url of sources){
     try {
       const pdf=await import(url);
       pdf.GlobalWorkerOptions.workerSrc=url.replace('pdf.min.mjs','pdf.worker.min.mjs');
       return pdf;
     }catch(e){last=e}
   }
   throw Error('Lettore PDF non disponibile. Controlla la connessione. '+(last?.message||''));
 })().catch(e=>{loading=null;throw e});
 return loading;
}
function blobOf(canvas){
 return new Promise((resolve,reject)=>canvas.toBlob(b=>b?resolve(b):reject(Error('Impossibile convertire una pagina del PDF.')),'image/jpeg',.91));
}
async function convert(file,{reportId,progress=()=>{},cancelled=()=>false}={}){
 if(!file||!(/\.pdf$/i.test(file.name)||file.type==='application/pdf'))throw Error('Seleziona un file PDF.');
 if(file.size>80*1024*1024)throw Error('Il PDF supera 80 MB. Riduci la dimensione prima di importarlo.');
 if(!window.SirPresentaPhotos?.upload)throw Error('Servizio immagini non disponibile.');
 const pdf=await engine();
 const bytes=new Uint8Array(await file.arrayBuffer());
 const task=pdf.getDocument({data:bytes,useSystemFonts:true});
 let doc;
 try{
  doc=await task.promise;
  if(doc.numPages>120)throw Error('Il PDF contiene più di 120 pagine. Dividilo in più presentazioni.');
  const result=[];
  for(let i=1;i<=doc.numPages;i++){
   if(cancelled())throw Error('Importazione annullata. Le slide non sono state modificate.');
   progress(i,doc.numPages,'Preparo la pagina '+i+' di '+doc.numPages+'…');
   const page=await doc.getPage(i);
   const original=page.getViewport({scale:1});
   const scale=Math.min(2.6,1920/original.width,1080/original.height);
   const viewport=page.getViewport({scale});
   const canvas=document.createElement('canvas');
   canvas.width=1920;canvas.height=1080;
   const ctx=canvas.getContext('2d',{alpha:false});
   if(!ctx)throw Error('Memoria grafica insufficiente.');
   ctx.fillStyle='#fff';ctx.fillRect(0,0,canvas.width,canvas.height);
   const offsetX=(1920-viewport.width)/2,offsetY=(1080-viewport.height)/2;
   await page.render({canvasContext:ctx,viewport,transform:[1,0,0,1,offsetX,offsetY]}).promise;
   const jpeg=await blobOf(canvas);
   canvas.width=0;canvas.height=0;
   if(cancelled())throw Error('Importazione annullata. Le slide non sono state modificate.');
   progress(i,doc.numPages,'Salvo la pagina '+i+' di '+doc.numPages+'…');
   const imageFile=new File([jpeg],'pdf-slide-'+String(i).padStart(3,'0')+'.jpg',{type:'image/jpeg'});
   const uploaded=await window.SirPresentaPhotos.upload(reportId,imageFile,msg=>progress(i,doc.numPages,msg));
   result.push({src:uploaded.src,name:'PDF IMPORTATO · '+file.name.slice(0,65)+' · pagina '+i});
   page.cleanup();
  }
  return result;
 }finally{try{await task.destroy()}catch(e){}}
}
window.SirPresentaPdfImport={convert};
})();
