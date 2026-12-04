const assert = require('assert').strict;
const fs = require('fs');
const vm = require('vm');
const path = require('path');
const source = fs.readFileSync(path.join(__dirname, '../hsctiles/pages/app.js'), 'utf8');
const elements = new Map();
const document = {getElementById(id) {
  if (!elements.has(id)) elements.set(id, {value: '4', disabled: false, textContent: ''});
  return elements.get(id);
}};
let finish, poll;
let progress = {stage: 'preparing', completed: 0, total: 8, workers: 4, elapsed_seconds: 5};
const context = vm.createContext({
  document, exportBusy: false, detectBusy: false, heatmapThresholdBusy: false, startBusy: false,
  state: {n_selected: 8, proposal_mode: 'heatmap', heatmap_threshold: .2, session_name: 'test'},
  activeDatasetOptions: () => ({enabled: true}),
  fetchJson(url, options) {
    if (url === '/api/export_status') return Promise.resolve(progress);
    assert.deepEqual(JSON.parse(options.body), {write_png: true, workers: 4,
      title_mode: 'detected', title_font_size: 22, session_name: 'test', heatmap_threshold: .2});
    return new Promise(resolve => {finish = resolve;});
  },
  setInterval(callback) {poll = callback; return 1;},
  clearInterval() {poll = null;},
});
vm.runInContext(source.match(/function updateHeatmapControls\([\s\S]*?\n\}/)[0], context);
vm.runInContext(source.match(/function setStatus\([\s\S]*?\n\}/)[0], context);
vm.runInContext(source.slice(source.indexOf('async function exportSelected('),
                            source.indexOf("document.getElementById('prev').onclick")), context);
document.getElementById('exportTitleMode').value = 'detected';
document.getElementById('exportTitleFontSize').value = '22';
document.getElementById('heatmapThreshold').value = '.2';
(async () => {
  const pending = vm.runInContext('exportSelected()', context);
  assert.equal(elements.get('export').textContent, 'Exporting ...');
  assert(elements.get('export').disabled);
  assert.equal(elements.get('detect').disabled, false, 'Detect remains available during export');
  assert(elements.get('heatmapThreshold').disabled);
  assert(elements.get('startButton').disabled);
  assert(elements.get('exportStatus').textContent.includes('loading images'));
  const initial = elements.get('exportStatus').textContent;
  vm.runInContext("setStatus('Loading page ...')", context);
  assert.equal(elements.get('exportStatus').textContent, initial);
  await poll();
  assert(elements.get('exportStatus').textContent.includes('0/8'));
  assert(elements.get('exportStatus').textContent.includes('loading images'));
  progress = {...progress, stage: 'exporting', completed: 4};
  await poll();
  assert(elements.get('exportStatus').textContent.includes('4/8'));
  vm.runInContext("detectBusy=true; updateHeatmapControls(); setStatus('Detecting ... inference: 2/5')", context);
  assert(elements.get('status').textContent.includes('Detecting'));
  assert(elements.get('exportStatus').textContent.includes('4/8'));
  finish({n_exported: 8, n_detections: 50, elapsed_seconds: 12.3, workers: 4, out_dir: '/test'});
  await pending;
  assert.equal(elements.get('export').textContent, 'Export Selected + CSV + REG');
  assert.equal(elements.get('export').disabled, true, 'Export stays disabled until active Detect finishes');
  vm.runInContext('detectBusy=false; updateHeatmapControls()', context);
  assert.equal(elements.get('export').disabled, false);
  assert(elements.get('exportStatus').textContent.includes('Exported 8'));
  assert.equal(poll, null);
  console.log('Export snapshots, concurrent Detect controls and independent progress passed.');
})().catch(error => {console.error(error); process.exitCode = 1;});
