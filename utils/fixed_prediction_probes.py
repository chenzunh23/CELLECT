"""Bounded, replayable prediction artifacts shared by validation and trace hooks."""
from __future__ import annotations

from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import torch
import torch.distributed as dist

from utils.training_resume import capture_rng, restore_rng
from utils.detection_postprocess import (detect_centers_with_scores, _compute_detection_peak_maps,
                                         ORDINAL_EXPECTATION_THRESHOLD)
from sam_backbone.losses import _boxes_from_centers_shapes


def atomic_npz(path, arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def prepared_probes(config):
    path = Path(config).expanduser().resolve()
    specs = json.loads(path.read_text())['probes']
    probes = []
    for spec in specs:
        key = spec['id']
        if not re.fullmatch(r'[A-Za-z0-9_.+\-]+', key) or any(p['id'] == key for p in probes):
            raise ValueError(f'Invalid/duplicate fixed probe id: {key!r}')
        source = Path(spec['input_npz'])
        source = source if source.is_absolute() else path.parent / source
        with np.load(source, allow_pickle=False) as data:
            image = data['image'].astype(np.float32)
            valid = data['valid'].astype(bool)
        if image.ndim != 3 or image.shape[0] != 3 or valid.shape != image.shape[-2:]:
            raise ValueError(f'Expected CHW RGB image and HW valid: {source}')
        if not np.isfinite(image).all() or not valid.any():
            raise ValueError(f'Invalid fixed probe: {source}')
        probes.append(dict(spec, image=torch.from_numpy(image)[None], valid=valid))
    if not probes:
        raise ValueError('Fixed probe config contains no probes')
    return probes


def default_indices(records, count):
    """Round-robin across source/parent/band before choosing another nearby tile."""
    groups = {}
    for i, record in enumerate(records):
        key = (str(record.dataset_source), str(record.relative_root),
               tuple(str(p).split('#')[0] for p in record.image_paths))
        groups.setdefault(key, []).append(i)
    pools = [sorted(pool, key=lambda i: (records[i].name, records[i].y0, records[i].x0))
             for _, pool in sorted(groups.items())]
    selected = []
    # Spread within a parent too: first, last, then intermediate records.
    pools = [pool[::2] + pool[1::2][::-1] if len(pool) < 3 else
             [pool[0], pool[-1]] + pool[1:-1] for pool in pools]
    while len(selected) < count and any(pools):
        for pool in pools:
            if pool and len(selected) < count:
                selected.append(pool.pop(0))
    return selected


class PredictionArtifacts:
    def __init__(self, args, output):
        self.args = args
        self.output = Path(output)
        self.saved_inputs = {}

    def settings(self):
        a = self.args
        return dict(nms_radius=a.nms_radius, confidence_score=a.confidence_score,
                    use_ordinal_expectation=bool(a.use_ordinal_expectation),
                    debug_ordinal_expectation=bool(a.debug_ordinal_expectation),
                    center_refinement=a.center_refinement,
                    center_refinement_radius=a.center_refinement_radius)

    @torch.no_grad()
    def save(self, model, outputs, image, valid, target, metadata):
        """All dense tensors are float32; masks only for capped low-threshold prompts."""
        input_path = self.output / 'inputs' / (metadata['probe'] + '.npz')
        if metadata['probe'] not in self.saved_inputs:
            frozen = dict(image=image.detach().float().cpu().numpy(), valid=np.asarray(valid, bool))
            digest = hashlib.sha256(frozen['image'].tobytes() + frozen['valid'].tobytes()).hexdigest()
            if input_path.exists():
                with np.load(input_path, allow_pickle=False) as old:
                    previous = hashlib.sha256(old['image'].tobytes() + old['valid'].tobytes()).hexdigest()
                if previous != digest:
                    raise ValueError(f'Fixed input changed: {input_path}')
            else:
                atomic_npz(input_path, frozen)
            self.saved_inputs[metadata['probe']] = digest
        import os
        arrays = {'input_reference': np.array(os.path.relpath(input_path, Path(target).parent))}
        dense = {}
        for key in ('confidence', 'shape', 'offset'):
            if key in outputs:
                value = outputs[key].detach().float()
                if value.ndim == 5:
                    value = value.flatten(0, 1)
                dense[key] = value
                arrays[key] = value.cpu().numpy()
        logits = dense['confidence']
        arrays['confidence_level'] = logits.argmax(1).cpu().numpy()
        arrays['score'] = (logits.sigmoid()[:, 0] if logits.shape[1] == 1 else
                           (logits.softmax(1) * torch.arange(logits.shape[1], device=logits.device)
                            [None, :, None, None]).sum(1) / (logits.shape[1] - 1)).cpu().numpy()
        thresholds = sorted(set([float(self.args.confidence_threshold), *self.args.fixed_val_thresholds]))
        if self.args.use_ordinal_expectation:
            thresholds = sorted(set([*thresholds, float(ORDINAL_EXPECTATION_THRESHOLD)]))
        all_centers = []
        all_bands = []
        all_shapes = []
        all_anchors = []
        all_scores = []
        detector_settings = self.settings()
        if detector_settings['use_ordinal_expectation']:
            detector_settings.update(use_ordinal_expectation=False, confidence_score='ordinal_expectation')
        effective_thresholds = []
        for index, threshold in enumerate(thresholds):
            score, _, debug = _compute_detection_peak_maps(dense, threshold=threshold,
                **{k: v for k, v in detector_settings.items() if not k.startswith('center_refinement')})
            arrays['detection_score'] = score.cpu().numpy()
            effective_thresholds.append(float(debug.get('effective_threshold', threshold)))
            found = detect_centers_with_scores(dense, threshold=threshold, **detector_settings)
            filtered = []
            for band, row in enumerate(found):
                xy = torch.as_tensor(row['xy'], device=logits.device)
                pixels = xy.round().long()
                mask = torch.as_tensor(np.asarray(valid)[band] if np.asarray(valid).ndim == 3 else valid,
                                       device=xy.device)
                keep = (pixels[:, 0] >= 0) & (pixels[:, 0] < mask.shape[-1]) & (pixels[:, 1] >= 0) & (pixels[:, 1] < mask.shape[-2])
                keep &= mask[pixels[:, 1].clamp(0, mask.shape[-2]-1),
                             pixels[:, 0].clamp(0, mask.shape[-1]-1)]
                xy = xy[keep]
                scores = torch.as_tensor(row['score'], device=xy.device)[keep]
                anchors = torch.as_tensor(row.get('anchor_xy', row['xy']), device=xy.device)[keep]
                filtered.append((xy, scores, anchors))
                arrays[f't{index}_band{band}_centers'] = xy.cpu().numpy()
                arrays[f't{index}_band{band}_scores'] = scores.cpu().numpy()
                arrays[f't{index}_band{band}_anchors'] = anchors.cpu().numpy()
            if index == 0:
                for band, (xy, scores, anchors) in enumerate(filtered):
                    # Highest score first, deterministic cap, independent of threshold debug count.
                    if xy.numel():
                        order = torch.argsort(scores, descending=True, stable=True)
                        xy, anchors, scores = xy[order], anchors[order], scores[order]
                    remaining = max(0, self.args.fixed_val_max_masks - sum(len(x) for x in all_centers))
                    all_centers.append(xy[:remaining])
                    all_anchors.append(anchors[:remaining])
                    all_scores.append(scores[:remaining])
                    pix = anchors[:remaining].round().long()
                    if 'shape' in dense:
                        all_shapes.append(dense['shape'][band, :, pix[:, 1], pix[:, 0]].T)
                    all_bands.extend([band] * min(len(xy), remaining))
        hw = tuple(image.shape[-2:])
        metadata = dict(metadata, thresholds=thresholds, input_sha256=self.saved_inputs[metadata['probe']],
                        settings=self.settings(), debug_settings=detector_settings,
                        effective_thresholds=effective_thresholds,
                        production_effective_threshold=float(ORDINAL_EXPECTATION_THRESHOLD if self.args.use_ordinal_expectation else self.args.confidence_threshold),
                        mask_prompt_threshold=thresholds[0], max_masks=self.args.fixed_val_max_masks,
                        mask_selection='highest predicted IoU', mask_prompt_center_only=bool(self.args.mask_prompt_center_only),
                        ellipse_sigma=float(self.args.ellipse_sigma),
                        score_definition='sigmoid heatmap or normalized ordinal expectation; detector uses settings',
                        mask_available=bool(hasattr(model, 'forward_sam_masks') and 'image_embeddings' in outputs))
        if metadata['mask_available']:
            xy = torch.cat(all_centers) if all_centers else logits.new_zeros((0, 2))
            bands = torch.tensor(all_bands, device=logits.device, dtype=torch.long)
            boxes = None
            if not self.args.mask_prompt_center_only and 'shape' in dense:
                shapes = torch.cat(all_shapes) if all_shapes else logits.new_zeros((0, 3))
                boxes = _boxes_from_centers_shapes(xy, shapes, image_size=hw, ellipse_sigma=self.args.ellipse_sigma)
            masks, iou = model.forward_sam_masks(outputs['image_embeddings'], bands, xy, boxes,
                multimask_output=True, chunk_size=min(16, max(1, self.args.mask_prompt_chunk_size)),
                output_size=hw if getattr(model, 'dynamic_image_size', False) else None)
            arrays.update(mask_centers=xy.cpu().numpy(), mask_band_indices=bands.cpu().numpy(),
                          mask_anchors=torch.cat(all_anchors).cpu().numpy(),
                          mask_scores=torch.cat(all_scores).cpu().numpy(),
                          candidate_mask_logits=masks.float().cpu().numpy(), candidate_mask_iou=iou.float().cpu().numpy(),
                          selected_candidate=iou.argmax(1).cpu().numpy())
            if boxes is not None:
                arrays['mask_boxes'] = boxes.cpu().numpy()
        arrays['metadata'] = np.array(json.dumps(metadata, allow_nan=False))
        atomic_npz(target, arrays)


class FixedValidationProbes:
    def __init__(self, args, output, data):
        self.exporter = PredictionArtifacts(args, Path(output) / 'fixed_probes')
        self.probes = []
        self.main = not dist.is_initialized() or dist.get_rank() == 0
        if not self.main or not getattr(args, 'fixed_val_probes_enabled', True):
            return
        config = args.fixed_val_probes or args.prediction_trace_probes
        if config:
            self.probes = prepared_probes(config)
        else:
            from astro_train_data import AstroCutoutDataset
            from astro_train_zarr_data import ZarrCutoutDataset
            indices = default_indices(data.val_records, args.fixed_val_count)
            cls = ZarrCutoutDataset if args.data_format == 'zarr' else AstroCutoutDataset
            dataset = cls([data.val_records[i] for i in indices], augment=False, **data.common_ds)
            for j, i in enumerate(indices):
                sample = dataset[j]
                image = sample['image'].clone().cpu()
                valid = sample.get('band_valid_mask', torch.isfinite(image).all(-3)).cpu().numpy()
                self.probes.append(dict(id=f'val_{j:02d}', name=data.val_records[i].name,
                    source=data.val_records[i].dataset_source, image=image, valid=valid,
                    x0=data.val_records[i].x0, y0=data.val_records[i].y0,
                    image_paths=list(data.val_records[i].image_paths),
                    relative_root=data.val_records[i].relative_root, patch=data.val_records[i].patch))
        root = self.exporter.output
        root.mkdir(parents=True, exist_ok=True)
        manifest = []
        for p in self.probes:
            image = p['image'].numpy()
            manifest.append({k: v for k, v in p.items() if k not in ('image', 'valid')})
            manifest[-1]['sha256'] = hashlib.sha256(image.tobytes() + p['valid'].tobytes()).hexdigest()
        path = root / 'manifest.json'
        text = json.dumps(dict(version=1, probes=manifest), indent=2)
        if path.exists() and path.read_text() != text:
            raise ValueError('Fixed validation probe manifest changed; choose a fresh output directory')
        for p in self.probes:
            atomic_npz(root / 'inputs' / (p['id'] + '.npz'),
                       dict(image=p['image'].numpy(), valid=p['valid']))
        path.write_text(text)

    def capture(self, model, *, epoch, device, amp_dtype, forward_fn):
        error = None
        if self.main and self.probes:
            state = capture_rng(device)
            modes = [(m, m.training) for m in model.modules()]
            try:
                model.eval()
                with torch.no_grad():
                    for p in self.probes:
                        image = p['image'][None].to(device=device, dtype=torch.float32)
                        context = torch.autocast(device.type, dtype=amp_dtype) if amp_dtype is not None else nullcontext()
                        with context:
                            outputs = forward_fn(model, image, {'dataset_source': [p.get('source', 'coadd')]})
                        with torch.autocast(device.type, dtype=amp_dtype) if amp_dtype is not None else nullcontext():
                            self.exporter.save(model, outputs, image[0], p['valid'],
                                self.exporter.output / f'epoch_{epoch+1:04d}' / f'{p["id"]}.npz',
                                dict(epoch=epoch+1, probe=p['id'], phase='validation'))
                        if getattr(self.exporter.args, 'fixed_val_quicklook', True):
                            from scripts.render_fixed_probe import render
                            snapshot = self.exporter.output / f'epoch_{epoch+1:04d}' / f'{p["id"]}.npz'
                            render(snapshot, snapshot.with_suffix('.png'))
            except Exception as exc:
                error = repr(exc)
            finally:
                for module, training in modes:
                    module.training = training
                restore_rng(state, device)
        if dist.is_initialized():
            message = [error]
            dist.broadcast_object_list(message, src=0)
            error = message[0]
        if error:
            raise RuntimeError(f'Fixed validation probe failed: {error}')


class ArtifactTraceRecorder:
    """Intercept the existing external sampling forward, without a second encoder pass."""
    def __init__(self, recorder, args, output):
        self.recorder = recorder
        self.exporter = PredictionArtifacts(args, Path(output) / 'artifacts')

    def maybe_capture(self, model, **kwargs):
        forward = kwargs['forward_fn']
        index = 0
        def recording_forward(model, image, batch):
            nonlocal index
            outputs = forward(model, image, batch)
            probes = getattr(self.recorder, 'probes', [])
            if index >= len(probes):
                raise ValueError('Artifact trace requires Recorder.probes matching forward order (1127 interface)')
            probe = probes[index]
            index += 1
            self.exporter.save(model, outputs, image[0], probe['valid'],
                self.exporter.output / f'epoch_{kwargs["epoch"]+1:04d}' /
                f'step_{kwargs["batch_step"]:07d}_{probe["id"]}.npz',
                dict(phase='dynamics', epoch=kwargs['epoch']+1, batch_step=kwargs['batch_step'],
                     optimizer_step=kwargs['optimizer_step'], iteration=kwargs['iteration'], probe=probe['id']))
            return outputs
        self.recorder.maybe_capture(model, **dict(kwargs, forward_fn=recording_forward))
