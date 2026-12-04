/* Run the real frontend functions in a small DOM harness; no browser packages. */
const assert = require('assert').strict;
const fs = require('fs');
const path = require('path');
const vm = require('vm');

class Element {
  constructor(tag='div') {
    this.tag=tag; this.children=[]; this.style={}; this.dataset={}; this.value='';
    this.classList={add(){},remove(){},toggle(){}};
  }
  set innerHTML(value) { this.html=value; this.children=[]; }
  get innerHTML() { return this.html || ''; }
  append(...elements) { this.children.push(...elements); }
  appendChild(element) { this.children.push(element); }
  addEventListener() {}
}

(async () => {
  const elements=new Map();
  const get=id => { if (!elements.has(id)) elements.set(id,new Element()); return elements.get(id); };
  const requests=[];
  let count=1, threshold=.5, oldCache=false;
  const state=()=>({started:true,proposal_mode:'heatmap',session_name:'test',heatmap_threshold:threshold,
    n_pages:1,patch:'p',patches:['p'],dataset:'jwst_abell',make_masks:false,n_selected:0,export_workers:1});
  const candidate=()=>({token:'t0',band:'F115W',detected:true,n_detections:count,selected:false,
    frame_rank:0,tile_length:1,patch:'p',tile_id:'x000_y000',x0:0,y0:0,x1:512,y1:512});
  const context={console,URLSearchParams,setTimeout,clearTimeout,setInterval,clearInterval,
    window:{setTimeout}, document:{getElementById:get,createElement:tag=>new Element(tag),querySelectorAll:()=>[]},
    fetch:async(url,options={})=>{
      requests.push({url,options});
      let result;
      if(url==='/api/heatmap_threshold') {
        threshold=JSON.parse(options.body).threshold;count=threshold===1?0:2;
        result={heatmap_threshold:threshold,n_images:oldCache?0:1,n_redecoded:oldCache?0:1,n_requires_detect:oldCache?1:0};
      } else if(url==='/api/detect_page') {count=3;result={n_images:1,n_detections:3};}
      else if(url==='/api/state') result=state();
      else if(url.startsWith('/api/page?')) result={candidates:[candidate()],bands:['F115W']};
      else throw new Error(`Unexpected request ${url}`);
      return {ok:true,text:async()=>JSON.stringify(result)};
    }};
  vm.createContext(context);
  const source=fs.readFileSync(path.join(__dirname,'../hsctiles/pages/app.js'),'utf8');
  const boundary=source.indexOf("\ndocument.getElementById('prev').onclick");
  assert(boundary>0);
  vm.runInContext(source.slice(0,boundary),context);
  context.initialState=state();
  vm.runInContext('state=initialState; showDetect=true;',context);
  await vm.runInContext('loadPage(0,true)',context);
  const image=()=>get('grid').children[0].children[0];
  const meta=()=>get('grid').children[0].children[1].children[1];
  const before=image().src;
  get('heatmapThreshold').value='.2';
  await vm.runInContext('applyHeatmapThreshold()',context);
  assert.notEqual(image().src,before,'image URL must change after threshold update');
  assert.match(image().src,/detect=1/);
  assert.match(meta().innerHTML,/detections=2/);
  assert.match(get('status').textContent,/2 detections/);
  assert.equal(get('detect').textContent,'Hide Detect');
  assert(!requests.some(r=>r.url==='/api/detect_page'),'native cached outputs should not rerun Detect');
  assert(requests.every(r=>r.options.cache==='no-store'));

  vm.runInContext('showDetect=false;',context);
  get('heatmapThreshold').value='.25';
  await vm.runInContext('applyHeatmapThreshold()',context);
  assert.equal(vm.runInContext('showDetect',context),true,'applying to cached results reveals them');
  assert.match(image().src,/detect=1/);

  oldCache=true;
  get('heatmapThreshold').value='.3';
  await vm.runInContext('applyHeatmapThreshold()',context);
  assert.equal(requests.filter(r=>r.url==='/api/detect_page').length,1,'old cache should rebuild automatically');
  assert.match(meta().innerHTML,/detections=3/);

  oldCache=false;
  get('heatmapThreshold').value='1';
  await vm.runInContext('applyHeatmapThreshold()',context);
  assert.match(meta().innerHTML,/detections=0/);
  assert.match(get('status').textContent,/0 detections/);
  vm.runInContext('busy=true; window.setTimeout(()=>{busy=false;},10);',context);
  const payload=await vm.runInContext('loadPage(0,true)',context);
  assert.equal(payload.candidates[0].n_detections,0,'queued reload must resolve with the fresh page');
  console.log('PASS: cache-busting, detection counts, automatic overlay/rebuild, zero detections and queued reload');
})().catch(error=>{console.error(error);process.exitCode=1;});
