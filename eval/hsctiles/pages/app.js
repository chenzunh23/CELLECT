let state = null;
let page = 0;
let busy = false;
let startBusy = false;
let optionsCache = null;
let selectedDataset = 'hsc_raw';
let showDetect = false;
let detectBusy = false;
let exportBusy = false;
let heatmapThresholdBusy = false;
let imageVersion = 0;
let viewShape = true;
let viewCenter = false;
let viewMasks = false;
let viewConfidence = false;
let viewInvert = false;
let smoothEnabled = false;
let smoothMode = 'gaussian';
let smoothSigma = 1.0;
let smoothRadius = 2;
let pendingSearchPage = null;
let lastCandidates = [];

async function fetchJson(url, options) {
  const res = await fetch(url, {cache: 'no-store', ...options});
  const text = await res.text();
  if (!res.ok) {
    try {
      const payload = JSON.parse(text);
      throw new Error(payload.error || text || res.statusText);
    } catch (_err) {
      throw new Error(text || res.statusText);
    }
  }
  return text ? JSON.parse(text) : {};
}

function setStatus(text, isError=false) {
  // Export and interactive detection have independent progress lines.
  if (String(text).startsWith('Export')) {
    const el = document.getElementById('exportStatus');
    el.textContent = text;
    el.className = isError ? 'status error' : 'status';
    return;
  }
  if (detectBusy && !isError && !/^(Detect|Running CELLECT)/.test(String(text))) return;
  const el = document.getElementById('status');
  el.textContent = text;
  el.className = isError ? 'status error' : 'status';
}

function selectedValues(select) {
  return Array.from(select.selectedOptions).map(opt => opt.value);
}

function fillSelect(select, values, defaults) {
  const defaultSet = new Set(defaults || []);
  select.innerHTML = '';
  for (const value of values || []) {
    const opt = document.createElement('option');
    opt.value = value;
    opt.textContent = value;
    opt.selected = defaultSet.has(value);
    select.appendChild(opt);
  }
}

function activeDatasetOptions() {
  return optionsCache && optionsCache.by_dataset ? optionsCache.by_dataset[selectedDataset] : null;
}

function datasetButton(label, detail, selected, enabled, onClick) {
  const button = document.createElement('button');
  button.className = selected ? 'datasetCard selected' : 'datasetCard';
  button.disabled = !enabled;
  const title = document.createElement('strong');
  title.textContent = label;
  const subtitle = document.createElement('span');
  subtitle.textContent = detail;
  button.append(title, subtitle);
  button.onclick = onClick;
  return button;
}

function openDatasetGroup(group) {
  const dialog = document.getElementById('datasetDialog');
  document.getElementById('datasetDialogTitle').textContent = group.label;
  const choices = document.getElementById('datasetChoices');
  choices.replaceChildren();
  for (const id of group.members) {
    const ds = optionsCache.by_dataset[id];
    if (!ds) continue;
    choices.appendChild(datasetButton(ds.label,
      ds.enabled ? `${(ds.patches || []).length} regions` : (ds.reason || 'not found'),
      id === selectedDataset, ds.enabled, () => {
        selectDataset(id);
        dialog.close();
      }));
  }
  dialog.showModal();
}

function renderDatasetCards() {
  const container = document.getElementById('datasetCards');
  container.replaceChildren();
  const groups = optionsCache.dataset_groups || (optionsCache.datasets || []).map(ds => ({label: ds.label, members: [ds.id]}));
  for (const group of groups) {
    const members = group.members.map(id => optionsCache.by_dataset[id]).filter(Boolean);
    const active = members.find(ds => ds.id === selectedDataset);
    const enabled = members.some(ds => ds.enabled);
    const detail = active ? active.label : (enabled ? (members.length > 1 ? 'Choose dataset…' : 'available') : 'not found');
    container.appendChild(datasetButton(group.label, detail, Boolean(active), enabled, () => {
      if (group.members.length > 1) openDatasetGroup(group);
      else selectDataset(group.members[0]);
    }));
  }
}

function selectDataset(datasetId) {
  selectedDataset = datasetId;
  renderDatasetCards();
  const cfg = activeDatasetOptions();
  if (!cfg) return;
  document.getElementById('tractLabel').textContent = datasetId === 'ztf' ? 'Field' : 'Tract';
  document.getElementById('tractInput').value = cfg.tract || 'default';
  fillSelect(document.getElementById('patchInput'), cfg.patches || [], cfg.default_patches || []);
  fillSelect(document.getElementById('bandInput'), cfg.bands || [], cfg.default_bands || []);
  const nmsInput = document.getElementById('nmsRadiusInput');
  nmsInput.value = String(cfg.default_nms_radius == null ? 3 : cfg.default_nms_radius);
  nmsInput.placeholder = String(cfg.default_nms_radius == null ? 3 : cfg.default_nms_radius);
  document.getElementById('nTilesInput').placeholder = String(cfg.default_n_tiles || 4);
  const lazyCosmos = datasetId === 'jwst_cosmos';
  document.getElementById('nTilesInput').disabled = lazyCosmos;
  document.getElementById('maxTilesInput').disabled = lazyCosmos;
  const framesInput = document.getElementById('framesPerTileInput');
  framesInput.placeholder = String(cfg.default_frames_per_tile || 1);
  framesInput.disabled = datasetId.startsWith('jwst');
  framesInput.value = datasetId.startsWith('jwst') ? '1' : '';
  document.getElementById('tilesPerPageInput').placeholder = String(cfg.default_tiles_per_page || 2);
  document.getElementById('startButton').disabled = !cfg.enabled;
  if (!cfg.enabled) setStatus(`${cfg.label} is a placeholder in this browser.`, true);
  else if (lazyCosmos) setStatus('All COSMOS tiles are searchable. FITS pixels load on demand in 4096×4096 parents; opening the browser does not scan mosaic coverage.');
  else setStatus(cfg.scaling ? `Input scaling: ${cfg.scaling}.` : '');
}

async function loadOptions() {
  optionsCache = await fetchJson('/api/options');
  selectedDataset = optionsCache.dataset || 'hsc_raw';
  renderDatasetCards();
  selectDataset(selectedDataset);
}

function imageUrl(c) {
  const params = [];
  const inputMode = window.ScaleControls && ScaleControls.isInputMode();
  if (window.ScaleControls) params.push(...ScaleControls.params());
  if (window.SnrControls) params.push(...SnrControls.params());
  if (window.MaskControls) params.push(...MaskControls.params());
  if (inputMode) params.push('input=1');
  if (smoothEnabled) {
    params.push(`smooth_mode=${encodeURIComponent(smoothMode)}`);
    params.push(`smooth_sigma=${encodeURIComponent(String(smoothSigma))}`);
    params.push(`smooth_radius=${encodeURIComponent(String(smoothRadius))}`);
  }
  if (viewInvert) params.push('invert=1');
  if (showDetect) {
    params.push('detect=1');
    params.push(`shape=${viewShape ? 1 : 0}`);
    params.push(`center=${viewCenter ? 1 : 0}`);
    params.push(`masks=${viewMasks ? 1 : 0}`);
    params.push(`confidence=${typeof viewConfidence !== 'undefined' && viewConfidence ? 1 : 0}`);
    if (inputMode) params.push('input_shape=1');
  }
  params.push(`v=${imageVersion}`);
  return params.length ? `/image/${c.token}.png?${params.join('&')}` : `/image/${c.token}.png`;
}

function confidenceLegendHtml(currentState) {
  const heatmap = currentState && (currentState.proposal_mode === 'heatmap' ||
    currentState.confidence_score === 'heatmap' ||
    (currentState.inference_parameters || {}).confidence_score === 'heatmap');
  if (heatmap) return 'Heatmap probability (before threshold / NMS): 0 ' +
    '<span style="display:inline-block;width:180px;height:12px;background:linear-gradient(to right,#2673ff,#00f259,#ffd90d,#ff0d1a)"></span> 1' +
    ' · continuous color; zero / invalid pixels transparent';
  return 'Confidence (pixel argmax, before threshold / NMS): ' +
    '<span style="color:#2673ff">■ 1</span> · <span style="color:#00f259">■ 2</span> · ' +
    '<span style="color:#ffd90d">■ 3</span> · <span style="color:#ff0d1a">■ 4</span> · 0 transparent';
}

function updateViewMenu() {
  const inputMode = window.ScaleControls && ScaleControls.isInputMode();
  const snrEnabled = window.SnrControls && SnrControls.isEnabled();
  const maskEnabled = window.MaskControls && MaskControls.isEnabled();
  const states = {inputScaling: inputMode, shape: viewShape, center: viewCenter, masks: viewMasks, confidence: viewConfidence, snrFilter: snrEnabled, maskFilter: maskEnabled, invert: viewInvert, smooth: smoothEnabled};
  document.getElementById('confidenceLegend').classList.toggle('hidden', !viewConfidence || !showDetect);
  document.getElementById('confidenceLegend').innerHTML = confidenceLegendHtml(state);
  for (const item of document.querySelectorAll('.viewItem')) {
    const key = item.dataset.view;
    item.querySelector('.viewCheck').textContent = states[key] ? '✓' : '';
  }
  if (window.ScaleControls) ScaleControls.refreshMenu();
}

function resetViewDefaults() {
  viewShape = true;
  viewCenter = false;
  viewMasks = false;
  viewConfidence = false;
  viewInvert = false;
  smoothEnabled = false;
  if (window.ScaleControls) ScaleControls.reset();
  if (window.SnrControls) SnrControls.reset();
  if (window.MaskControls) MaskControls.reset();
  updateViewMenu();
}

async function toggleViewItem(key) {
  if (!state || !state.started) return;
  if (key === 'inputScaling') {
    if (window.ScaleControls) {
      await ScaleControls.setMode('input');
      return;
    }
  }
  if (key === 'shape') viewShape = !viewShape;
  if (key === 'center') viewCenter = !viewCenter;
  if (key === 'masks') {
    if (state.make_masks === false) { setStatus('Mask decoding is disabled on this server.'); return; }
    if (!showDetect) { setStatus('Run Detect to view masks.'); return; }
    viewMasks = !viewMasks;
  }
  if (key === 'confidence') {
    if (!showDetect) { setStatus('Run Detect to view confidence.'); return; }
    viewConfidence = !viewConfidence;
  }
  if (key === 'snrFilter') {
    if (window.SnrControls) {
      SnrControls.open();
      return;
    }
  }
  if (key === 'maskFilter') {
    if (window.MaskControls) {
      MaskControls.open();
      return;
    }
  }
  if (key === 'invert') viewInvert = !viewInvert;
  if (key === 'smooth') {
    openSmooth();
    return;
  }
  updateViewMenu();
  setStatus(viewStatusText());
  await loadPage(page, true);
}

function viewStatusText() {
  const smoothText = smoothEnabled
    ? `${smoothMode} ${smoothMode === 'gaussian' ? `sigma=${smoothSigma}, r=${Math.ceil(2 * smoothSigma)}` : `r=${smoothRadius}`}`
    : 'off';
  const scaleText = window.ScaleControls ? ScaleControls.statusText() : 'default';
  const snrText = window.SnrControls ? SnrControls.statusText() : 'snr=off';
  const maskText = window.MaskControls ? MaskControls.statusText() : 'mask filter=off';
  return `View: scale=${scaleText}, ${snrText}, ${maskText}, shape=${viewShape ? 'on' : 'off'}, center=${viewCenter ? 'on' : 'off'}, masks=${viewMasks ? 'on' : 'off'}, confidence=${viewConfidence ? 'on' : 'off'}, invert=${viewInvert ? 'on' : 'off'}, smooth=${smoothText}.`;
}

function candidateCell(c) {
  const cell = document.createElement('div');
  cell.className = c.selected ? 'cell selected' : 'cell';
  const img = document.createElement('img');
  img.loading = 'lazy';
  img.src = imageUrl(c);
  img.alt = c.token;
  const label = document.createElement('label');
  label.className = 'label';
  const box = document.createElement('input');
  box.type = 'checkbox';
  box.checked = c.selected;
  box.addEventListener('change', async () => {
    box.disabled = true;
    try {
      await fetchJson('/api/select', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({token: c.token, selected: box.checked})
      });
      c.selected = box.checked;
      cell.className = c.selected ? 'cell selected' : 'cell';
      await refreshState(false);
    } catch (err) {
      box.checked = !box.checked;
      setStatus(String(err), true);
    } finally {
      box.disabled = false;
    }
  });
  const meta = document.createElement('div');
  meta.className = 'meta';
  const visit = c.visit == null ? '' : ` group=${c.visit}`;
  const weight = Number.isFinite(c.weight) ? c.weight.toPrecision(4) : '';
  const scale = Number.isFinite(c.scale) ? c.scale.toPrecision(4) : '';
  const det = c.detected ? ` detections=${c.n_detections}` : '';
  const snrMeta = c.detected && window.SnrControls ? SnrControls.labelText(c.token) : '';
  const snrLine = snrMeta ? `<span class="snrMeta">${snrMeta}</span>` : '';
  meta.innerHTML = `<strong>${c.token} ${c.band}${visit}${det}</strong><span>${c.dataset || ''} ${c.patch} ${c.tile_id} frame ${c.frame_rank + 1}/${c.tile_length}</span><span>local X=[${c.x0},${c.x1}) Y=[${c.y0},${c.y1})</span><span>weight=${weight} scale=${scale}</span>${snrLine}`;
  label.append(box, meta);
  cell.append(img, label);
  return cell;
}

function showMenu() {
  document.getElementById('menu').classList.remove('hidden');
  document.getElementById('browserHeader').classList.add('hidden');
  document.getElementById('grid').innerHTML = '';
  setStatus('');
  showDetect = false;
  resetViewDefaults();
  loadOptions().catch(err => setStatus(String(err), true));
}

async function refreshState(updateTitle=true) {
  state = await fetchJson('/api/state');
  const exportWorkers = document.getElementById('exportWorkers');
  if (exportWorkers.dataset.session !== state.session_name) {
    exportWorkers.value = state.export_workers || 4;
    document.getElementById('exportTitleMode').value = state.export_title_mode || 'detected';
    document.getElementById('exportTitleFontSize').value = state.export_title_font_size || 22;
    exportWorkers.dataset.session = state.session_name;
  }
  if (!state.started) {
    showMenu();
    return;
  }
  document.getElementById('menu').classList.add('hidden');
  document.getElementById('browserHeader').classList.remove('hidden');
  document.getElementById('titleDataset').textContent = state.dataset_label || state.dataset || 'Dataset';
  document.getElementById('titleTract').textContent = state.tract;
  const patchSelect = document.getElementById('patchSelect');
  if (updateTitle) fillSelect(patchSelect, state.patches, [state.patch]);
  document.getElementById('detect').textContent = showDetect ? 'Hide Detect' : 'Detect';
  document.getElementById('detect').disabled = detectBusy;
  updateViewMenu();
  updateHeatmapControls();
  const warningText = state.warnings && state.warnings.length ? ` Warnings: ${state.warnings.join(' | ')}` : '';
  const loadingText = state.dataset === 'jwst_cosmos' ? ' All tiles searchable; 4096×4096 FITS parents load on demand (empty edge tiles included).' : '';
  setStatus(`${state.dataset_label || state.dataset} ${state.patch}: ${state.n_candidates} frames from ${state.n_tiles} spatial tiles; groups/tile=${state.frames_per_tile}; tiles/page=${state.tiles_per_page}; detect batch=${state.detect_batch_size}; nms=${state.nms_radius}; selected ${state.n_selected}. Scaling=${state.scaling_mode}; checkpoint=${state.checkpoint_name}.${loadingText}${warningText}`, Boolean(warningText));
}

async function startBrowser() {
  if (startBusy || exportBusy || detectBusy || heatmapThresholdBusy) return;
  const cfg = activeDatasetOptions();
  if (!cfg || !cfg.enabled) {
    setStatus('Selected dataset is not available yet.', true);
    return;
  }
  const nRaw = document.getElementById('nTilesInput').value.trim();
  const framesRaw = document.getElementById('framesPerTileInput').value.trim();
  const tilesPageRaw = document.getElementById('tilesPerPageInput').value.trim();
  const nmsRaw = document.getElementById('nmsRadiusInput').value.trim();
  const maxTiles = selectedDataset === 'jwst_cosmos' || document.getElementById('maxTilesInput').checked;
  const payload = {
    dataset: selectedDataset,
    tract: document.getElementById('tractInput').value.trim() || cfg.tract || 'default',
    patches: selectedValues(document.getElementById('patchInput')),
    bands: selectedValues(document.getElementById('bandInput')),
    run_name: document.getElementById('runNameInput').value.trim(),
    n_tiles: maxTiles || !nRaw ? null : Number(nRaw),
    nms_radius: nmsRaw ? Number(nmsRaw) : Number(cfg.default_nms_radius || 3),
    frames_per_tile: framesRaw ? Number(framesRaw) : null,
    tiles_per_page: tilesPageRaw ? Number(tilesPageRaw) : null,
    all_tiles: maxTiles
  };
  startBusy = true;
  document.getElementById('startButton').disabled = true;
  try {
    setStatus('Building browser state...');
    await fetchJson('/api/start', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)});
    page = 0;
    showDetect = false;
    resetViewDefaults();
    await refreshState();
    await loadPage(0);
  } finally {
    startBusy = false;
    const currentCfg = activeDatasetOptions();
    document.getElementById('startButton').disabled = !currentCfg || !currentCfg.enabled;
  }
}

function viewData() {
  const cfg = activeDatasetOptions();
  const label = cfg && cfg.label ? cfg.label : selectedDataset;
  if (selectedDataset !== 'hsc_image') {
    alert(`Data quality preview for ${label}: to be implemented`);
    return;
  }
  window.location.href = '/pages/data_quality.html';
}

async function changePatch() {
  const patch = document.getElementById('patchSelect').value;
  await fetchJson('/api/set_patch', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({patch})});
  page = 0;
  showDetect = false;
  resetViewDefaults();
  await refreshState();
  await loadPage(0);
}

async function loadPage(nextPage, preserveDetect=false) {
  if (!state || !state.started) return;
  if (busy) {
    if (preserveDetect) {
      await new Promise(resolve => window.setTimeout(resolve, 100));
      return loadPage(nextPage, preserveDetect);
    }
    return;
  }
  busy = true;
  imageVersion += 1;
  if (!preserveDetect) {
    showDetect = false;
    document.getElementById('detect').textContent = 'Detect';
  }
  updateViewMenu();
  page = Math.max(0, Math.min(nextPage, state.n_pages - 1));
  document.getElementById('pageInput').value = page + 1;
  document.getElementById('pageText').textContent = `/ ${state.n_pages}`;
  document.getElementById('prev').disabled = page <= 0;
  document.getElementById('next').disabled = page >= state.n_pages - 1;
  const grid = document.getElementById('grid');
  grid.innerHTML = '<div class="empty">Loading</div>';
  try {
    if (preserveDetect && showDetect && window.SnrControls && SnrControls.isEnabled()) {
      const snrResult = await SnrControls.prepare();
      if (snrResult) {
        const snrLabel = SnrControls.methodLabel();
        setStatus(`${snrLabel} SNR>${Number(snrResult.threshold).toFixed(1)}: sources=${snrResult.n_sources}, bad=${snrResult.n_bad} on ${snrResult.n_images} images.`);
      }
    }
    const payload = await fetchJson(`/api/page?page=${page}`);
    lastCandidates = payload.candidates || [];
    const nColumns = Math.max(2, payload.bands.length);
    grid.style.gridTemplateColumns = `repeat(${nColumns}, minmax(140px, 1fr))`;
    grid.innerHTML = '';
    if (!payload.candidates.length) {
      grid.innerHTML = '<div class="empty">No frames on this page for the available band intersection.</div>';
    } else {
      for (const c of payload.candidates) grid.appendChild(candidateCell(c));
    }
    return payload;
  } catch (err) {
    lastCandidates = [];
    grid.innerHTML = `<div class="empty error">${String(err)}</div>`;
  } finally {
    busy = false;
  }
}

function openSearch() {
  if (!state || !state.started) return;
  pendingSearchPage = null;
  document.getElementById('searchStatus').textContent = '';
  document.getElementById('tileMapImage').src = `/tile_map/${encodeURIComponent(state.patch)}.png?patch=${encodeURIComponent(state.patch)}&v=${Date.now()}`;
  document.getElementById('searchOverlay').classList.remove('hidden');
  document.getElementById('tileIdInput').focus();
}

function closeSearch() {
  pendingSearchPage = null;
  for (const id of ['tileIdInput', 'tileYInput', 'pixelXInput', 'pixelYInput']) {
    document.getElementById(id).value = '';
  }
  document.getElementById('searchStatus').textContent = '';
  document.getElementById('searchOverlay').classList.add('hidden');
}

function smoothKernelText() {
  if (smoothMode === 'gaussian') {
    const sigma = Number(smoothSigma);
    const r = Math.max(1, Math.ceil(2 * sigma));
    return `Gaussian: sigma=${sigma.toFixed(2)}, r=ceil(2sigma)=${r}, D=${2 * r + 1}.`;
  }
  const r = Math.max(1, Math.round(Number(smoothRadius)));
  return `${smoothMode === 'boxcar' ? 'Boxcar' : 'Tophat'}: r=${r}, D=${2 * r + 1}.`;
}

function refreshSmoothDialog() {
  document.getElementById('smoothModeSelect').value = smoothMode;
  document.getElementById('smoothSigmaInput').value = String(smoothSigma);
  document.getElementById('smoothRadiusInput').value = String(smoothRadius);
  refreshSmoothDialogLayout();
}

function refreshSmoothDialogLayout() {
  const gaussian = smoothMode === 'gaussian';
  document.getElementById('smoothSigmaLabel').classList.toggle('hidden', !gaussian);
  document.getElementById('smoothSigmaInput').classList.toggle('hidden', !gaussian);
  document.getElementById('smoothRadiusLabel').classList.toggle('hidden', gaussian);
  document.getElementById('smoothRadiusInput').classList.toggle('hidden', gaussian);
  document.getElementById('smoothKernelText').textContent = smoothKernelText();
}

function openSmooth() {
  if (!state || !state.started) return;
  refreshSmoothDialog();
  document.getElementById('smoothOverlay').classList.remove('hidden');
}

function closeSmooth() {
  document.getElementById('smoothOverlay').classList.add('hidden');
}

async function applySmooth() {
  smoothMode = document.getElementById('smoothModeSelect').value;
  smoothSigma = Math.max(0.1, Number(document.getElementById('smoothSigmaInput').value || 1.0));
  smoothRadius = Math.max(1, Math.round(Number(document.getElementById('smoothRadiusInput').value || 1)));
  smoothEnabled = true;
  updateViewMenu();
  closeSmooth();
  setStatus(viewStatusText());
  await loadPage(page, true);
}

async function disableSmooth() {
  smoothEnabled = false;
  updateViewMenu();
  closeSmooth();
  setStatus(viewStatusText());
  await loadPage(page, true);
}

async function runTileSearch(mode, jump=true) {
  if (!state || !state.started) return;
  const isTile = mode === 'tile_xy';
  const xInput = document.getElementById(isTile ? 'tileIdInput' : 'pixelXInput');
  const yInput = document.getElementById(isTile ? 'tileYInput' : 'pixelYInput');
  const body = {mode};
  if (isTile) {
    const raw = xInput.value.trim();
    const yRaw = yInput.value.trim();
    if (!raw) {
      document.getElementById('searchStatus').textContent = 'Enter a tile id such as 0,1, 000,001, or x000_y001.';
      pendingSearchPage = null;
      return;
    }
    body.tile_id = raw;
    if (yRaw) body.y = Number(yRaw);
  } else {
    const x = Number(xInput.value);
    const y = Number(yInput.value);
    if (!Number.isFinite(x) || !Number.isFinite(y)) {
      document.getElementById('searchStatus').textContent = 'Enter valid x and y values.';
      pendingSearchPage = null;
      return;
    }
    body.x = x;
    body.y = y;
  }
  try {
    const result = await fetchJson('/api/find_tile', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(body)
    });
    pendingSearchPage = Number(result.page);
    if (jump) {
      const targetPage = pendingSearchPage;
      closeSearch();
      await loadPage(targetPage);
    } else {
      document.getElementById('searchStatus').textContent =
        `${result.tile_id} local X=[${result.x0},${result.x1}) Y=[${result.y0},${result.y1}) on page ${result.page_display}/${result.n_pages}.`;
    }
  } catch (err) {
    pendingSearchPage = null;
    document.getElementById('searchStatus').textContent = String(err);
  }
}

async function detectPage() {
  if (!state || !state.started) return;
  if (detectBusy) {
    setStatus('Detection is already running on the current page...');
    return;
  }
  if (showDetect) {
    showDetect = false;
    document.getElementById('detect').textContent = 'Detect';
    await loadPage(page, true);
    return;
  }
  detectBusy = true;
  updateHeatmapControls();
  const detectSession = state.session_name;
  document.getElementById('detect').disabled = true;
  document.getElementById('detect').textContent = 'Detecting...';
  document.getElementById('viewButton').disabled = true;
  setStatus('Running CELLECT detection on the current page...');
  let polling = false;
  const timer = setInterval(async () => {
    if (polling) return;
    polling = true;
    try {
      const progress = await fetchJson('/api/detect_status');
      if (detectBusy && !['idle', 'done', 'failed'].includes(progress.stage)) {
        const label = {waiting_for_model: 'waiting for the current model batch', loading_model: 'loading model', preparing_inputs: 'reading / scaling inputs',
          inference: 'model inference', decoding_masks: 'decoding masks'}[progress.stage] || progress.stage;
        setStatus(`Detecting ... ${label}: ${progress.completed}/${progress.total} images, ${Math.round(progress.elapsed_seconds || 0)} s elapsed.`);
      }
    } catch (_) { /* The main detection request reports errors. */ }
    finally { polling = false; }
  }, 1500);
  try {
    const result = await fetchJson('/api/detect_page', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({page, session_name: detectSession})
    });
    if (result.n_images === 0 && result.n_failed_images > 0) {
      throw new Error(`Detection failed: ${(result.errors || []).join(' | ')}`);
    }
    showDetect = true;
    imageVersion += 1;
    if (window.SnrControls && SnrControls.isEnabled()) {
      await SnrControls.prepare();
    }
    await refreshState(false);
    if (detectSession && state.session_name !== detectSession) {
      showDetect = false;
      throw new Error('Browser session changed in another tab. Reload this page and run Detect again.');
    }
    await loadPage(page, true);
    const failureText = result.n_failed_images ? ` Failed images: ${result.n_failed_images}. ${(result.errors || []).join(' | ')}` : '';
    setStatus(`Detected current page: ${result.n_images} images, ${result.n_detections} detections.${failureText}`, Boolean(result.n_failed_images));
  } catch (err) {
    setStatus(String(err), true);
  } finally {
    clearInterval(timer);
    detectBusy = false;
    updateHeatmapControls();
    document.getElementById('detect').disabled = false;
    document.getElementById('detect').textContent = showDetect ? 'Hide Detect' : 'Detect';
    document.getElementById('viewButton').disabled = false;
  }
}

function updateHeatmapControls() {
  const heatmap = state && state.proposal_mode === 'heatmap';
  const disabled = !heatmap || detectBusy || exportBusy || heatmapThresholdBusy;
  for (const id of ['heatmapThreshold','heatmapThresholdSlider','applyHeatmapThreshold','resetHeatmapThreshold']) {
    document.getElementById(id).disabled = disabled;
  }
  document.getElementById('detect').disabled = detectBusy || heatmapThresholdBusy;
  document.getElementById('export').disabled = detectBusy || exportBusy || heatmapThresholdBusy;
  const cfg = activeDatasetOptions();
  document.getElementById('startButton').disabled = startBusy || detectBusy || exportBusy || heatmapThresholdBusy || !cfg || !cfg.enabled;
  if (!heatmapThresholdBusy) {
    const value = state && state.heatmap_threshold != null ? state.heatmap_threshold : .5;
    document.getElementById('heatmapThreshold').value = value;
    document.getElementById('heatmapThresholdSlider').value = value;
  }
  document.getElementById('heatmapThresholdStatus').textContent = heatmapThresholdBusy ? 'Updating ...' :
    (heatmap ? `Applied: ${state.heatmap_threshold}; export saves default 0.5 + final.` : 'Heatmap checkpoints only');
}

async function applyHeatmapThreshold() {
  if (heatmapThresholdBusy || detectBusy || exportBusy || !state || state.proposal_mode !== 'heatmap') return;
  const value = Number(document.getElementById('heatmapThreshold').value);
  if (!Number.isFinite(value) || value <= 0 || value > 1) throw new Error('Heatmap threshold must be greater than 0 and at most 1.');
  heatmapThresholdBusy = true;
  updateHeatmapControls();
  setStatus(`Updating heatmap threshold to ${value} ...`);
  try {
    const result = await fetchJson('/api/heatmap_threshold', {method:'POST',
      headers:{'Content-Type':'application/json'},body:JSON.stringify({threshold:value, page, session_name:state.session_name})});
    if (result.n_requires_detect) {
      setStatus('Updating older cached heatmap detections ...');
      await fetchJson('/api/detect_page', {method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({page,session_name:state.session_name})});
    }
    // Applying a threshold to existing results should immediately show those
    // results, even if the previous overlay was hidden.
    if (result.n_images || result.n_redecoded || result.n_requires_detect) showDetect = true;
    await refreshState(false);
    const payload = await loadPage(page, true);
    if (payload) {
      const candidates = payload.candidates || [];
      const nImages = candidates.filter(c => c.detected).length;
      const nDetections = candidates.reduce((sum,c) => sum + (c.detected ? Number(c.n_detections || 0) : 0),0);
      setStatus(`Heatmap threshold ${result.heatmap_threshold}: ${nImages} images, ${nDetections} detections. Images and counts refreshed.`);
    }
  } finally {
    heatmapThresholdBusy = false;
    updateHeatmapControls();
  }
}

async function exportSelected() {
  if (exportBusy || heatmapThresholdBusy || detectBusy) return;
  if (state && state.proposal_mode === 'heatmap' && Number(document.getElementById('heatmapThreshold').value) !== Number(state.heatmap_threshold)) {
    await applyHeatmapThreshold();
  }
  const workers = Number(document.getElementById('exportWorkers').value);
  if (!Number.isInteger(workers) || workers < 1) throw new Error('Export workers must be a positive integer.');
  const titleMode = document.getElementById('exportTitleMode').value;
  const titleFontSize = Number(document.getElementById('exportTitleFontSize').value);
  if (!Number.isFinite(titleFontSize) || titleFontSize < 4 || titleFontSize > 256) throw new Error('Title size must be between 4 and 256.');
  exportBusy = true;
  updateHeatmapControls();
  document.getElementById('export').disabled = true;
  document.getElementById('export').textContent = 'Exporting ...';
  document.getElementById('exportWorkers').disabled = true;
  document.getElementById('exportTitleMode').disabled = true;
  document.getElementById('exportTitleFontSize').disabled = true;
  setStatus(`Exporting ... loading images and preparing detections (${state.n_selected} images, ${workers} workers).`);
  let polling = false;
  const timer = setInterval(async () => {
    if (polling) return;
    polling = true;
    try {
      const progress = await fetchJson('/api/export_status');
      if (exportBusy && ['preparing', 'exporting'].includes(progress.stage)) {
        const phase = progress.stage === 'preparing' ? 'loading images / preparing detections' : 'processing / writing files';
        const variant = progress.variant ? ` [${progress.variant}, threshold ${progress.heatmap_threshold}]` : '';
        setStatus(`Exporting ...${variant} ${phase}: ${progress.completed}/${progress.total} images, ${progress.workers} workers, ${Math.round(progress.elapsed_seconds || 0)} s elapsed.`);
      }
    } catch (_) { /* The export request reports errors. */ }
    finally { polling = false; }
  }, 2000);
  try {
    const confidenceView = {};
    if (typeof window !== 'undefined' && window.ScaleControls) {
      for (const entry of ScaleControls.params()) {
        const split = entry.indexOf('=');
        confidenceView[decodeURIComponent(entry.slice(0, split))] = decodeURIComponent(entry.slice(split + 1));
      }
      confidenceView.input_image = ScaleControls.isInputMode();
      confidenceView.invert_background = viewInvert;
      confidenceView.smooth_mode = smoothEnabled ? smoothMode : 'none';
      confidenceView.smooth_sigma = smoothSigma;
      confidenceView.smooth_radius = smoothRadius;
    }
    const result = await fetchJson('/api/export', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({write_png: true, workers, title_mode: titleMode, title_font_size: titleFontSize,
        session_name: state.session_name, heatmap_threshold: state.heatmap_threshold,
        ...(Object.keys(confidenceView).length ? {confidence_view: confidenceView} : {})})
    });
    const timing = Number.isFinite(result.elapsed_seconds) ? ` in ${result.elapsed_seconds.toFixed(1)} s (${result.workers} workers)` : '';
    const versions = result.n_versions ? ` Default 0.5 and final versions saved separately.` : '';
    setStatus(`Exported ${result.n_exported} raw frames and ${result.n_detections} final detections${timing} to ${result.out_dir}; selection CSV: ${result.selection_csv}; detection REG (tile + parent coordinates) saved.${versions}`);
  } catch (err) {
    setStatus(`Export failed: ${err}`, true);
    throw err;
  } finally {
    exportBusy = false;
    updateHeatmapControls();
    clearInterval(timer);
    document.getElementById('export').textContent = 'Export Selected + CSV + REG';
    document.getElementById('exportWorkers').disabled = false;
    document.getElementById('exportTitleMode').disabled = false;
    document.getElementById('exportTitleFontSize').disabled = false;
  }
}

document.getElementById('prev').onclick = () => loadPage(page - 1);
document.getElementById('next').onclick = () => loadPage(page + 1);
document.getElementById('pageInput').addEventListener('keydown', (event) => {
  if (event.key === 'Enter') {
    event.preventDefault();
    loadPage(Number(document.getElementById('pageInput').value || 1) - 1).catch(err => setStatus(String(err), true));
  }
});
document.getElementById('searchButton').onclick = () => openSearch();
document.getElementById('closeSearch').onclick = () => closeSearch();
document.getElementById('tileSearchGo').onclick = () => runTileSearch('tile_xy');
document.getElementById('pixelSearchGo').onclick = () => runTileSearch('pixel_xy');
document.getElementById('searchOverlay').addEventListener('click', (event) => {
  if (event.target.id === 'searchOverlay') closeSearch();
});
document.getElementById('closeSmooth').onclick = () => closeSmooth();
document.getElementById('applySmoothButton').onclick = () => applySmooth().catch(err => setStatus(String(err), true));
document.getElementById('smoothOffButton').onclick = () => disableSmooth().catch(err => setStatus(String(err), true));
document.getElementById('smoothModeSelect').addEventListener('change', () => {
  smoothMode = document.getElementById('smoothModeSelect').value;
  refreshSmoothDialog();
});
document.getElementById('smoothSigmaInput').addEventListener('input', () => {
  smoothSigma = Math.max(0.1, Number(document.getElementById('smoothSigmaInput').value || 1.0));
  refreshSmoothDialogLayout();
});
document.getElementById('smoothRadiusInput').addEventListener('input', () => {
  smoothRadius = Math.max(1, Math.round(Number(document.getElementById('smoothRadiusInput').value || 1)));
  refreshSmoothDialogLayout();
});
document.getElementById('smoothOverlay').addEventListener('click', (event) => {
  if (event.target.id === 'smoothOverlay') closeSmooth();
});
for (const id of ['tileIdInput', 'tileYInput']) {
  document.getElementById(id).addEventListener('keydown', (event) => {
    if (event.key === 'Enter') {
      event.preventDefault();
      runTileSearch('tile_xy').catch(err => {
        document.getElementById('searchStatus').textContent = String(err);
      });
    }
  });
}
for (const id of ['pixelXInput', 'pixelYInput']) {
  document.getElementById(id).addEventListener('keydown', (event) => {
    if (event.key === 'Enter') {
      event.preventDefault();
      runTileSearch('pixel_xy').catch(err => {
        document.getElementById('searchStatus').textContent = String(err);
      });
    }
  });
}
document.getElementById('back').onclick = () => showMenu();
document.getElementById('detect').onclick = () => detectPage().catch(err => setStatus(String(err), true));
document.getElementById('viewButton').onclick = (event) => {
  event.stopPropagation();
  document.getElementById('viewDropdown').classList.toggle('hidden');
  updateViewMenu();
};
for (const item of document.querySelectorAll('.viewItem')) {
  item.onclick = (event) => {
    event.stopPropagation();
    toggleViewItem(item.dataset.view).catch(err => setStatus(String(err), true));
  };
}
document.addEventListener('click', (event) => {
  const menu = document.querySelector('.viewMenu');
  if (menu && !menu.contains(event.target)) document.getElementById('viewDropdown').classList.add('hidden');
});
document.getElementById('patchSelect').onchange = () => changePatch().catch(err => setStatus(String(err), true));
document.getElementById('heatmapThresholdSlider').oninput = event => {
  document.getElementById('heatmapThreshold').value = event.target.value;
};
document.getElementById('heatmapThresholdSlider').onchange = () => applyHeatmapThreshold().catch(err => setStatus(String(err),true));
document.getElementById('heatmapThreshold').oninput = event => {
  document.getElementById('heatmapThresholdSlider').value = event.target.value;
};
document.getElementById('heatmapThreshold').onkeydown = event => {
  if (event.key === 'Enter') applyHeatmapThreshold().catch(err => setStatus(String(err),true));
};
document.getElementById('applyHeatmapThreshold').onclick = () => applyHeatmapThreshold().catch(err => setStatus(String(err),true));
document.getElementById('resetHeatmapThreshold').onclick = () => {
  document.getElementById('heatmapThreshold').value=.5;
  applyHeatmapThreshold().catch(err => setStatus(String(err),true));
};
document.getElementById('export').onclick = () => exportSelected().catch(err => setStatus(String(err), true));
document.getElementById('startButton').onclick = () => startBrowser().catch(err => setStatus(String(err), true));
document.getElementById('viewDataButton').onclick = () => viewData();
if (window.ScaleControls) {
  ScaleControls.init({
    fetchJson,
    setStatus,
    firstToken: () => (lastCandidates[0] ? lastCandidates[0].token : ''),
    onChange: async () => {
      updateViewMenu();
      setStatus(viewStatusText());
      await loadPage(page, true);
    }
  });
}
if (window.SnrControls) {
  SnrControls.init({
    currentState: () => state,
    fetchJson,
    setStatus,
    currentPage: () => page,
    detectActive: () => showDetect,
    statusText: viewStatusText,
    reload: async () => {
      updateViewMenu();
      setStatus(viewStatusText());
      await loadPage(page, true);
    }
  });
}
if (window.MaskControls) {
  MaskControls.init({
    currentState: () => state,
    setStatus,
    detectActive: () => showDetect,
    reload: async () => {
      updateViewMenu();
      setStatus(viewStatusText());
      await loadPage(page, true);
    }
  });
}

(async () => {
  try {
    await loadOptions();
    await refreshState();
  } catch (err) {
    setStatus(String(err), true);
  }
})();

const datasetDialog = document.getElementById('datasetDialog');
document.getElementById('datasetDialogClose').addEventListener('click', () => datasetDialog.close());
datasetDialog.addEventListener('click', event => {
  if (event.target !== datasetDialog) return;
  const r = datasetDialog.getBoundingClientRect();
  if (event.clientX < r.left || event.clientX > r.right || event.clientY < r.top || event.clientY > r.bottom) datasetDialog.close();
});
