/* Source sort semantics: numeric order, ties, missing values, stable identities. */
'use strict';
const assert=require('assert');
const fs=require('fs');
const vm=require('vm');
const path=require('path');
const html=fs.readFileSync(path.join(__dirname,'../hsctiles/pages/native_sam.html'),'utf8');
const source=html.split('<script>')[1].split('</script>')[0].replace('init().catch(fail);','');
const context=vm.createContext({console,localStorage:{getItem:()=>null,setItem:()=>{}}});
vm.runInContext(source,context);
const rows=[
  {id:101,x:10,y:20,pred_iou:.1,stability:.9,area_ratio_prompt:2},
  {id:202,x:2,y:30,pred_iou:.9,stability:.2,area_ratio_prompt:.5},
  {id:303,x:10,y:10,pred_iou:.9,stability:.8,area_ratio_prompt:10},
  {id:404,x:null,y:1,pred_iou:NaN,stability:null,area_ratio_prompt:Infinity}
];
context.rows=rows;
const indices=(key,direction)=>Array.from(vm.runInContext(`orderedSourceRows(rows,${JSON.stringify(key)},${JSON.stringify(direction)}).map(entry=>entry.index)`,context));
assert.deepStrictEqual(indices('x','asc'),[1,2,0,3]);
assert.deepStrictEqual(indices('x','desc'),[0,2,1,3]);
assert.deepStrictEqual(indices('y','asc'),[3,2,0,1]);
assert.deepStrictEqual(indices('pred_iou','desc'),[1,2,0,3]);
assert.deepStrictEqual(indices('pred_iou','asc'),[0,1,2,3]);
assert.deepStrictEqual(indices('stability','asc'),[1,2,0,3]);
assert.deepStrictEqual(indices('area_ratio_prompt','desc'),[2,0,1,3]);
assert.deepStrictEqual(indices('original','asc'),[0,1,2,3]);
assert.deepStrictEqual(indices('original','desc'),[3,2,1,0]);
assert.deepStrictEqual(indices('invalid','asc'),[0,1,2,3]);
assert.deepStrictEqual(rows.map(r=>r.id),[101,202,303,404]); // Input detection catalog is never reordered.
const ordered=context.orderedSourceRows(rows,'area_ratio_prompt','desc');
assert.strictEqual(ordered[0].row,rows[2]);
assert.strictEqual(ordered[0].index,2); // Click uses detector index, not visible row number.
vm.runInContext("let sourceLoads=0;loadSource=()=>{sourceLoads++;};sourceContext={index:2,order:[2,0,1],total:3};",context);
vm.runInContext('stepSource(1);',context);
assert.strictEqual(vm.runInContext('sourceContext.index',context),0);
vm.runInContext('stepSource(1);stepSource(1);',context);
assert.strictEqual(vm.runInContext('sourceContext.index',context),1);
vm.runInContext('stepSource(-1);',context);
assert.strictEqual(vm.runInContext('sourceContext.index',context),0);
assert.strictEqual(vm.runInContext('sourceLoads',context),3);
console.log('Source quality sorting checks passed.');
