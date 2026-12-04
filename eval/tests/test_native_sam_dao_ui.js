/* Exercise the actual scale editor and detector switching with a local DOM. */
'use strict';
const assert=require('assert'),fs=require('fs'),path=require('path');
const {JSDOM}=require('jsdom');
const html=fs.readFileSync(path.join(__dirname,'../hsctiles/pages/native_sam.html'),'utf8');
const dom=new JSDOM(html,{url:'http://localhost/',runScripts:'outside-only'});
const w=dom.window,d=w.document;
const defaults={selection:{},detection:{},sam:{},mask_filter:{},display:{},sextractor:{},dao:{}};
d.querySelectorAll('[data-section]').forEach(el=>{
 defaults[el.dataset.section][el.dataset.key]=el.type==='checkbox'?el.checked:el.type==='number'?Number(el.value):el.value;
});
Object.assign(defaults.selection,{dataset:'jwst_abell',tract:'default',patch:'x+01_y+00',bands:['F115W'],tiles:['x001_y004']});
Object.assign(defaults.sam,{checkpoint:'/native_b.pth',input_format:'float',normalization:'training'});
defaults.display.smooth_mode='none';defaults.display.background='zscale';
defaults.dao={scales:[{size:5,sigma:.8},{size:11,sigma:2}],merge_radius:1.5};
const options={default_config:defaults,presets:{normal:{},improved:{}},native_sam_models:[],
 native_checkpoints:{vit_b:'/native_b.pth'},dao_limits:{max_scales:8,max_kernel_size:63}};
const requests=[];
w.fetch=async(url,params)=>{
 let value;
 if(url==='api/options')value=options;
 else if(url.startsWith('api/catalog'))value={patches:['x+01_y+00'],patch:'x+01_y+00',bands:['F115W'],tiles:['x001_y004']};
 else if(url==='api/runs')value={runs:[]};
 else if(url==='api/config'){
  const body=JSON.parse(params.body);requests.push(body);
  value={run_id:'ui_test',status:'draft',revision:requests.length,config:body.config,results:[],completed:0,total:0};
 }else throw new Error('Unexpected API '+url);
 return {ok:true,json:async()=>value};
};
const flush=()=>new Promise(resolve=>setTimeout(resolve,10));
const change=async el=>{el.dispatchEvent(new w.Event('change',{bubbles:true}));await flush();};
(async()=>{
 w.eval(html.split('<script>')[1].split('</script>')[0]);await flush();await flush();
 assert.strictEqual(d.getElementById('error').textContent,'');
 const method=d.getElementById('method');method.value='dao';await change(method);
 assert.strictEqual(d.getElementById('daoDetails').hidden,false);
 assert.strictEqual(d.getElementById('threshold').value,'4');
 assert.strictEqual(d.getElementById('threshold').hasAttribute('max'),false);
 assert.strictEqual(d.getElementById('nmsRadius').disabled,true);
 assert.strictEqual(d.querySelector('#rawSource [value=segmentation]').disabled,true);
 assert(d.querySelector('#rawSource [value=kron]').textContent.includes('DAO'));
 assert.deepStrictEqual(requests[requests.length-1].config.dao.scales,[{size:5,sigma:.8},{size:11,sigma:2}]);
 d.getElementById('addDaoScale').click();await flush();
 assert.strictEqual(d.getElementById('daoScales').children.length,3);
 assert.strictEqual(requests[requests.length-1].config.dao.scales[2].size,17);
 const third=d.getElementById('daoScales').children[2];
 third.querySelector('[name=size]').value='21';await change(third.querySelector('[name=size]'));
 assert.strictEqual(requests[requests.length-1].config.dao.scales[2].size,21);
 const count=d.getElementById('daoScaleCount');count.value='1';await change(count);
 assert.strictEqual(d.getElementById('daoScales').children.length,1);
 assert.strictEqual(d.querySelector('[data-dao-remove]').disabled,true);
 count.value='3';await change(count);
 d.querySelector('[data-dao-remove="1"]').click();await flush();
 assert.strictEqual(requests[requests.length-1].config.dao.scales.length,2);
 d.getElementById('threshold').value='5.5';await change(d.getElementById('threshold'));
 assert.strictEqual(requests[requests.length-1].config.detection.threshold,5.5);
 method.value='heatmap';await change(method);
 assert.strictEqual(d.getElementById('daoDetails').hidden,true);
 assert.strictEqual(d.getElementById('threshold').max,'1');
 assert.strictEqual(d.getElementById('threshold').value,'0.5');
 assert.strictEqual(d.getElementById('nmsRadius').disabled,false);
 assert.strictEqual(d.getElementById('error').textContent,'');
 console.log('DAO editor: add/remove/count/edit/threshold and detector switching passed.');
 dom.window.close();
})().catch(e=>{console.error(e);dom.window.close();process.exitCode=1;});
