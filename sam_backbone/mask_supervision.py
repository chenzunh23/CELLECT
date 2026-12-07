"""Sparse instance prompts and partial-label mask losses for SAM training."""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F


def instance_prompts(batch, outputs, device):
    bands = int(outputs['confidence'].shape[1])
    h, w = outputs['confidence'].shape[-2:]
    rows, centers, shapes, indices, ids = [], [], [], [], []
    for b, by_band in enumerate(batch.get('band_mask_instances', [])):
        for band, instances in enumerate(by_band):
            if not instances or 'band_shape_source_ids' not in batch:
                continue
            lookup = {int(s): j for j, s in enumerate(batch['band_shape_source_ids'][b][band].tolist())}
            for row in instances:
                j = lookup.get(row['source_id'])
                if j is None:
                    continue  # A cropped fringe without its source center is not a prompt.
                center = batch['band_shape_source_centers'][b][band][j]
                shape = batch['band_shape_source_values'][b][band][j]
                if not (torch.isfinite(center).all() and torch.isfinite(shape).all()
                        and 0 <= center[0] < w and 0 <= center[1] < h and row['mask'].any()):
                    continue
                rows.append(row); centers.append(center); shapes.append(shape)
                indices.append(b*bands+band); ids.append(row['source_id'])
    if not rows:
        return None
    centers = torch.stack(centers).to(device=device, dtype=torch.float32)
    shapes = torch.stack(shapes).to(device=device, dtype=torch.float32)
    return dict(batch_indices=torch.tensor(indices, device=device), centers=centers,
        prompt_shapes=shapes, target_shapes=shapes, weights=centers.new_ones(len(rows)),
        mask_target_weights=centers.new_ones(len(rows)), source_ids=torch.tensor(ids, device=device),
        instance_masks=rows)


def combine_prompts(mandatory, gt, pred, *, pred_ratio, max_gt=128, max_pred=128):
    """Keep every labelled source; other points share the remaining per-image cap.

    GT/pred quota is selected by the epoch schedule, not by weighting the same
    labelled sources twice. A nonpositive cap retains the historical unlimited
    option for ordinary points. Labelled prompts survive the all-predicted phase.
    Unfilled GT/predicted quotas remain empty; neither pool fills the other pool.
    """
    sets = [(2, mandatory), (0, gt), (1, pred)]
    sets = [(kind, p) for kind, p in sets if p is not None]
    if not sets:
        return None
    anchor = sets[0][1]['centers']
    # Transfer discrete metadata in one packed operation, preserving int64
    # source IDs. Reading individual CUDA scalars synchronizes once per prompt.
    offsets, sizes, groups = {}, {}, {}
    index_parts, source_parts = [], []
    count = 0
    for kind, p in sets:
        indices = p['batch_indices'].to(dtype=torch.long)
        offsets[kind], sizes[kind], groups[kind] = count, len(indices), {}
        count += len(indices)
        index_parts.append(indices)
        source_parts.append(p['source_ids'].to(dtype=torch.long) if 'source_ids' in p else
                            torch.full_like(indices, -1))
    source_ids = torch.cat(source_parts)
    metadata = torch.stack((torch.cat(index_parts), source_ids), dim=1).cpu().tolist()
    for kind, p in sets:
        start = offsets[kind]
        for j, (flat, _) in enumerate(metadata[start:start + sizes[kind]]):
            groups[kind].setdefault(flat, []).append(j)

    selected, kinds, instances = [], [], []
    for flat in sorted({key for group in groups.values() for key in group}):
        labelled = groups.get(2, {}).get(flat, [])
        protected_ids = set()
        protected_centers = None
        if labelled:
            ix = torch.tensor(labelled, device=anchor.device, dtype=torch.long)
            selected.append((2, ix))
            kinds.extend([2] * len(labelled))
            instances.extend(mandatory['instance_masks'][j] for j in labelled)
            protected_ids = {metadata[offsets[2] + j][1] for j in labelled}
            protected_centers = mandatory['centers'].index_select(0, ix)
        pools = {0: None, 1: None}
        for kind, p in [(0, gt), (1, pred)]:
            if p is None:
                continue
            rows = groups[kind].get(flat, [])
            if kind == 0 and protected_ids and 'source_ids' in p:
                rows = [j for j in rows if metadata[offsets[kind] + j][1] not in protected_ids]
            ix = torch.tensor(rows, device=anchor.device, dtype=torch.long)
            if kind == 1 and protected_centers is not None and len(ix):
                # Keep distinct nearby children; remove only coincident predicted prompts.
                ix = ix[torch.cdist(p['centers'][ix], protected_centers).min(dim=1).values > 1.0]
            # Keep the same pool order, randperm calls and quotas as before.
            pools[kind] = ix[torch.randperm(len(ix), device=ix.device)]
        n_gt = 0 if pools[0] is None else len(pools[0])
        n_pred = 0 if pools[1] is None else len(pools[1])
        cap = (max_gt if pred_ratio <= 0 else max_pred if pred_ratio >= 1
               else round((1-pred_ratio)*max_gt + pred_ratio*max_pred))
        if (max_gt <= 0 and pred_ratio < 1) or (max_pred <= 0 and pred_ratio > 0):
            cap = len(labelled) + n_gt + n_pred
        remaining = max(0, cap-len(labelled))
        want_pred = round(remaining*pred_ratio)
        npred, ngt = min(want_pred, n_pred), min(remaining-want_pred, n_gt)
        for kind, amount in ((0, ngt), (1, npred)):
            if amount:
                selected.append((kind, pools[kind][:amount]))
                kinds.extend([kind] * amount)
                instances.extend([None] * amount)
    if not selected:
        return None
    # Unselected pools must not promote a selected field's dtype or attach an
    # otherwise unused predicted output to the autograd graph.
    used_kinds = {kind for kind, _ in selected}
    used_sets = [(kind, p) for kind, p in sets if kind in used_kinds]
    packed_offsets, count = {}, 0
    for kind, _ in used_sets:
        packed_offsets[kind] = count
        count += sizes[kind]
    gather = torch.cat([ix + packed_offsets[kind] for kind, ix in selected])
    keys = ('batch_indices', 'centers', 'prompt_shapes', 'target_shapes', 'weights', 'mask_target_weights')
    # A single gather per field also avoids building one SelectBackward node
    # per predicted prompt, while retaining gradients to its shape and center.
    result = {key: (used_sets[0][1][key] if len(used_sets) == 1 else
                    torch.cat([p[key] for _, p in used_sets])).index_select(0, gather) for key in keys}
    result['source_kind'] = torch.tensor(kinds, device=anchor.device)
    id_gather = gather if len(used_sets) == len(sets) else torch.cat([ix + offsets[kind] for kind, ix in selected])
    result['source_ids'] = source_ids.index_select(0, id_gather)
    result['instance_masks'] = instances
    return result


def partial_targets(prompts, batch, *, image_hw, mask_hw, device):
    """Instance coverage, trusted sky and observed coverage at mask resolution.

    Labelled prompts supervise mask/non-mask throughout observed coverage.
    Unlabelled prompts use only trusted sky as negatives; a low-resolution sky
    cell must be entirely trusted. Area averaging preserves small positives and
    partial observed coverage. Independent parent/child masks remain overlapping.
    """
    n = len(prompts['centers']); h, w = image_hw
    rows = prompts.get('instance_masks', [None]*n)
    if not any(row is not None for row in rows):
        # No positive instance targets (the normal HSC path). Pool each image
        # ONCE before indexing prompts instead of materializing N*H*W copies.
        # Pooling and indexing commute here because positive is identically 0.
        flat = prompts['batch_indices']
        coverage = None if batch is None else batch.get('band_valid_mask')
        sky = None if batch is None else batch.get('band_trusted_background')
        if coverage is not None:
            observed = coverage.to(device=device, dtype=torch.float32).reshape(-1,h,w)
        elif sky is not None:
            observed = torch.ones_like(sky.to(device=device,dtype=torch.float32).reshape(-1,h,w))
        else:
            observed = torch.ones((1,*mask_hw),device=device)
        negative = (torch.zeros_like(observed) if sky is None else
                    sky.to(device=device,dtype=torch.float32).reshape(-1,h,w)*observed)
        if tuple(observed.shape[-2:]) != tuple(mask_hw):
            observed = F.interpolate(observed[:,None],size=mask_hw,mode='area')[:,0]
            negative = F.interpolate(negative[:,None],size=mask_hw,mode='area')[:,0]
            negative = (negative >= 1-1e-6).float()
        if coverage is None and sky is None:
            valid = observed.expand(n,-1,-1)
            negative = negative.expand(n,-1,-1)
        else:
            valid = observed[flat]
            negative = negative[flat]
        return (torch.zeros_like(valid),negative,valid,
                torch.ones(n,device=device),torch.zeros(n,device=device,dtype=torch.bool))
    positive = torch.zeros((n, h, w), device=device)
    quality = torch.ones(n, device=device)
    labelled = torch.zeros(n, device=device, dtype=torch.bool)
    for i, row in enumerate(prompts.get('instance_masks', [None]*n)):
        if row is None:
            continue
        x, y = int(row['x0']), int(row['y0']); mh, mw = row['mask'].shape
        xa, ya, xb, yb = max(0, x), max(0, y), min(w, x+mw), min(h, y+mh)
        if xa >= xb or ya >= yb:
            continue
        positive[i, ya:yb, xa:xb] = row['mask'][ya-y:yb-y, xa-x:xb-x].to(device)
        quality[i] = float(row['weight'])
        labelled[i] = True
    flat = prompts['batch_indices']
    valid = torch.ones_like(positive)
    negative = torch.zeros_like(positive)
    if batch is not None:
        if 'band_valid_mask' in batch:
            valid = batch['band_valid_mask'].to(device).reshape(-1, h, w)[flat].float()
        if 'band_trusted_background' in batch:
            negative = batch['band_trusted_background'].to(device).reshape(-1, h, w)[flat].float()
    positive *= valid
    negative *= valid * (positive == 0)
    labelled &= positive.sum((-1, -2)) > 0
    if tuple(mask_hw) != tuple(image_hw):
        def down(x):
            return F.interpolate(x[:, None], size=mask_hw, mode='area')[:, 0]
        positive, negative, valid = down(positive), down(negative), down(valid)
        negative = (negative >= 1-1e-6).float()
    return positive, negative, valid, quality, labelled


def partial_bce_dice(logits, positive, negative, labelled, *, valid=None):
    """Full-instance BCE/Dice when labelled; trusted-sky BCE otherwise.

    ``positive`` and ``valid`` are area-averaged fractions of the original input
    cell, not a hard nearest-neighbour mask. For a labelled instance, every
    observed pixel outside that instance is negative, including dense-label
    ignore pixels. BCE is an ordinary pixel mean, without separately balancing
    positive/negative classes. Fractional no-data coverage remains excluded.

    For unlabelled prompts, only ``negative`` (trusted background) contributes
    BCE and Dice is disabled. The caller retains per-prompt weighting/reduction.
    """
    logits = logits.float()
    coverage = torch.ones_like(positive) if valid is None else valid
    coverage = coverage.to(dtype=logits.dtype).clamp(0, 1)[:, None]
    pos = torch.minimum(positive.to(dtype=logits.dtype).clamp_min(0)[:, None], coverage)
    neg = torch.minimum(negative.to(dtype=logits.dtype).clamp_min(0)[:, None], coverage)
    pos_count = pos.sum((-1, -2))
    valid_count = coverage.sum((-1, -2))
    neg_count = neg.sum((-1, -2))
    has_label = labelled[:, None] & (pos_count > 0)

    # Equivalent to BCEWithLogits(target=pos/coverage), weighted by coverage.
    # This form avoids treating the unobserved fraction of a cell as background.
    positive_loss = F.softplus(-logits)
    negative_loss = F.softplus(logits)
    full_bce = (positive_loss*pos + negative_loss*(coverage-pos)).sum((-1, -2))
    full_bce = full_bce / valid_count.clamp_min(1e-6)
    sky_bce = (negative_loss*neg).sum((-1, -2)) / neg_count.clamp_min(1e-6)
    bce = torch.where(has_label, full_bce, sky_bce)

    prob = logits.sigmoid()
    dice = 1-(2*(prob*pos).sum((-1, -2))+1)/(
        (prob*coverage).sum((-1, -2))+pos_count+1)
    dice = torch.where(has_label, dice, torch.zeros_like(dice))
    eligible = has_label | (neg_count > 0)
    return bce, dice, eligible[:, 0]


@torch.no_grad()
def mask_iou_targets(logits, prompts, labelled, *, image_hw, batch=None, chunk_size=16):
    """Detached GT IoU for every candidate at the inference image resolution.

    Resize logits with bilinear interpolation before thresholding at zero,
    matching the binary inference mask. Use original instance pixels rather
    than thresholded, downsampled GT so tiny masks survive. Ignore unobserved
    pixels in both intersection and union. Unlabelled prompts have no target
    (their returned zero rows must be excluded by the caller's loss weights).
    Chunks bound the memory needed for full-resolution multimask predictions.
    """
    n, candidates = logits.shape[:2]
    targets = logits.new_zeros((n, candidates), dtype=torch.float32)
    indices = torch.where(labelled.to(device=logits.device, dtype=torch.bool))[0]
    if not len(indices):
        return targets
    h, w = map(int, image_hw)
    masks = prompts.get('instance_masks', [None]*n)
    valid = None
    if batch is not None and 'band_valid_mask' in batch:
        valid = batch['band_valid_mask'].to(device=logits.device, dtype=torch.bool).reshape(-1, h, w)
    flat_indices = prompts['batch_indices'].to(device=logits.device, dtype=torch.long)
    for selected in indices.split(max(1, int(chunk_size))):
        truth = torch.zeros((len(selected), h, w), device=logits.device, dtype=torch.bool)
        for row_index, prompt_index in enumerate(selected.tolist()):
            row = masks[prompt_index]
            if row is None:
                raise ValueError('A labelled IoU prompt requires an instance mask')
            x, y = int(row['x0']), int(row['y0'])
            mh, mw = row['mask'].shape
            xa, ya, xb, yb = max(0, x), max(0, y), min(w, x+mw), min(h, y+mh)
            if xa < xb and ya < yb:
                truth[row_index, ya:yb, xa:xb] = row['mask'][ya-y:yb-y, xa-x:xb-x].to(
                    device=logits.device, dtype=torch.bool)
        work = logits[selected].float()
        if tuple(work.shape[-2:]) != (h, w):
            work = F.interpolate(work, size=(h, w), mode='bilinear', align_corners=False)
        prediction = work > 0
        if valid is not None:
            observed = valid[flat_indices[selected]]
            truth &= observed
            prediction &= observed[:, None]
        intersection = (prediction & truth[:, None]).sum((-1, -2), dtype=torch.float32)
        union = (prediction.sum((-1, -2), dtype=torch.float32)
                 + truth.sum((-1, -2), dtype=torch.float32)[:, None] - intersection)
        targets[selected] = intersection / union.clamp_min(1)
    return targets


def area_ratio_penalty(ratio, lower, upper):
    if lower <= 0 or upper <= lower:
        raise ValueError('mask area bounds require 0 < lower < upper')
    log_r = ratio.clamp_min(1e-8).log()
    return F.relu(math.log(lower)-log_r) + F.relu(log_r-math.log(upper))
