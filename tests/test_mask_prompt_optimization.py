"""Check packed prompt assembly against the old per-source implementation."""
import unittest

import torch

from sam_backbone.losses import _build_gt_prompt_tensors
from sam_backbone.mask_supervision import combine_prompts


FIELDS = ('batch_indices', 'centers', 'prompt_shapes', 'target_shapes',
          'weights', 'mask_target_weights')


def _legacy_combine(mandatory, gt, pred, *, pred_ratio, max_gt, max_pred):
    sets = [(2, mandatory), (0, gt), (1, pred)]
    sets = [(kind, p) for kind, p in sets if p is not None]
    if not sets:
        return None
    device = sets[0][1]['centers'].device
    flats = sorted({int(i) for _, p in sets for i in p['batch_indices'].tolist()})
    selected = []
    for flat in flats:
        labelled = [] if mandatory is None else torch.where(mandatory['batch_indices'] == flat)[0].tolist()
        selected.extend((2, mandatory, j) for j in labelled)
        protected_ids = set() if mandatory is None else set(mandatory['source_ids'][labelled].tolist())
        protected_centers = None if not labelled else mandatory['centers'][labelled]
        pools = {}
        for kind, p in ((0, gt), (1, pred)):
            if p is None:
                pools[kind] = []
                continue
            ix = torch.where(p['batch_indices'] == flat)[0]
            if kind == 0 and 'source_ids' in p:
                ix = ix[torch.tensor([int(s) not in protected_ids for s in p['source_ids'][ix].tolist()],
                                     device=device, dtype=torch.bool)]
            if kind == 1 and protected_centers is not None and len(ix):
                ix = ix[torch.cdist(p['centers'][ix], protected_centers).min(dim=1).values > 1.0]
            pools[kind] = ix[torch.randperm(len(ix), device=device)].tolist()
        cap = (max_gt if pred_ratio <= 0 else max_pred if pred_ratio >= 1 else
               round((1-pred_ratio)*max_gt+pred_ratio*max_pred))
        if (max_gt <= 0 and pred_ratio < 1) or (max_pred <= 0 and pred_ratio > 0):
            cap = len(labelled)+len(pools[0])+len(pools[1])
        remaining = max(0, cap-len(labelled))
        want_pred = round(remaining*pred_ratio)
        npred, ngt = min(want_pred, len(pools[1])), min(remaining-want_pred, len(pools[0]))
        selected.extend((0, gt, j) for j in pools[0][:ngt])
        selected.extend((1, pred, j) for j in pools[1][:npred])
    if not selected:
        return None
    result = {k: torch.stack([p[k][j] for _, p, j in selected]) for k in FIELDS}
    result['source_kind'] = torch.tensor([kind for kind, _, _ in selected], device=device)
    result['source_ids'] = torch.tensor([int(p['source_ids'][j]) if 'source_ids' in p else -1
                                        for _, p, j in selected], device=device, dtype=torch.long)
    result['instance_masks'] = [p['instance_masks'][j] if kind == 2 else None for kind, p, j in selected]
    return result


def _pool(flat, xy, ids=None, *, device, requires_grad=False):
    n = len(flat)
    centers = torch.tensor(xy, device=device, dtype=torch.float32, requires_grad=requires_grad)
    shapes = (torch.arange(n*3, device=device, dtype=torch.float32).reshape(n, 3)+1).requires_grad_(requires_grad)
    out = dict(batch_indices=torch.tensor(flat, device=device), centers=centers,
               prompt_shapes=shapes, target_shapes=shapes.detach(), weights=centers.new_ones(n),
               mask_target_weights=centers.new_ones(n))
    if ids is not None:
        out['source_ids'] = torch.tensor(ids, device=device, dtype=torch.long)
    return out


class PromptOptimizationTest(unittest.TestCase):
    def check_combine(self, device):
        big = 2 ** 55
        mandatory = _pool([3, 0, 3], [[8, 8], [2, 2], [10, 10]], [big+7, big+1, big+13], device=device)
        mandatory['instance_masks'] = [{'row': j} for j in range(3)]
        gt = _pool([0, 3, 0, 3, 2, 0], [[2, 2], [8, 8], [3, 3], [9, 9], [1, 1], [4, 4]],
                   [big+1, big+7, big+2, big+8, big+7, big+4], device=device)
        pred = _pool([3, 0, 3, 0, 3, 0, 2], [[8, 9], [2, 2], [3.1, 4.4], [1, 2],
                                            [9.1, 4.4], [1.5, 4], [5, 5]],
                     device=device, requires_grad=True)
        for m, g, p, ratio, gcap, pcap in [
            (mandatory, gt, pred, .5, 4, 5),
            (mandatory, gt, None, 0, 2, 9),
            (mandatory, None, pred, 1, 1, 3),
            (mandatory, gt, pred, .5, 0, 5),
            (None, None, pred, 0, 2, 3),
            (None, gt, None, 0, 100, 5),
            (mandatory, None, None, 1, 1, 1),
            (None, None, None, 1, 1, 1),
        ]:
            with self.subTest(device=device, ratio=ratio, gt=gcap, pred=pcap):
                kwargs = dict(pred_ratio=ratio, max_gt=gcap, max_pred=pcap)
                def rng_state():
                    return torch.cuda.get_rng_state(device) if device.type == 'cuda' else torch.get_rng_state()
                torch.manual_seed(847)
                expected = _legacy_combine(m, g, p, **kwargs)
                final_rng = rng_state()
                torch.manual_seed(847)
                new = combine_prompts(m, g, p, **kwargs)
                self.assertTrue(torch.equal(rng_state(), final_rng))
                if expected is None:
                    self.assertIsNone(new)
                    continue
                for k in FIELDS + ('source_kind', 'source_ids'):
                    torch.testing.assert_close(new[k], expected[k], atol=0, rtol=0)
                for a, b in zip(new['instance_masks'], expected['instance_masks']):
                    self.assertIs(a, b)
                if (new['source_kind'] == 1).any():
                    for key, source in (('prompt_shapes', pred['prompt_shapes']), ('centers', pred['centers'])):
                        coeffs = torch.arange(len(new[key]), device=device)[:, None]
                        grad_old, = torch.autograd.grad((coeffs*expected[key]).sum(), source)
                        grad_new, = torch.autograd.grad((coeffs*new[key]).sum(), source)
                        torch.testing.assert_close(grad_new, grad_old, atol=0, rtol=0)

    def test_cpu_values_order_and_gradients(self):
        self.check_combine(torch.device('cpu'))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required for GPU equivalence')
    def test_cuda_values_order_and_gradients(self):
        self.check_combine(torch.device('cuda', 0))

    def test_gt_exact_ids_fallback_and_sampling(self):
        big = 2 ** 55
        centers = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
        shape = torch.arange(12, dtype=torch.float32).reshape(1, 1, 3, 2, 2)
        ids = torch.tensor([big+1, big+2, big+3, big+4])
        batch = dict(band_centers=[[centers]], band_shape=shape, band_ids=[[ids]],
                     band_center_only_mask=torch.tensor([[[[False, True], [True, False]]]]),
                     band_shape_source_ids=[[torch.tensor([big+4, big+1, big+2])]],
                     band_shape_source_values=[[torch.tensor([[9., 1, .3], [8., 2., .1], [7., 3., .2]])]])
        outputs = dict(confidence=torch.zeros(1, 1, 1, 2, 2))
        torch.manual_seed(41)
        chosen = torch.randperm(len(ids))[:3]
        final_rng = torch.get_rng_state()
        torch.manual_seed(41)
        built = _build_gt_prompt_tensors(outputs, batch, device=torch.device('cpu'),
                                        max_gt_per_sample=3, sample_fraction=1.)
        expected_shape = torch.tensor([[8., 2., .1], [7., 3., .2], [1., 5., 9.], [9., 1., .3]])
        self.assertTrue(torch.equal(torch.get_rng_state(), final_rng))
        torch.testing.assert_close(built['centers'], centers[chosen])
        torch.testing.assert_close(built['prompt_shapes'], expected_shape[chosen], atol=0, rtol=0)
        torch.testing.assert_close(built['target_shapes'], expected_shape[chosen], atol=0, rtol=0)
        torch.testing.assert_close(built['source_ids'], ids[chosen], atol=0, rtol=0)
        torch.testing.assert_close(built['weights'], torch.tensor([1., .2, .2, 1.])[chosen])

    def test_unused_pools_do_not_promote_dtype_or_add_gradients(self):
        device = torch.device('cpu')
        gt = _pool([0], [[2, 2]], [1], device=device, requires_grad=True)
        pred = _pool([0], [[5, 5]], device=device)
        pred['prompt_shapes'] = pred['prompt_shapes'].bfloat16().requires_grad_()
        # round(1 * .8) = 1, so the GT pool is present but entirely unused.
        out = combine_prompts(None, gt, pred, pred_ratio=.8, max_gt=1, max_pred=1)
        self.assertEqual(out['prompt_shapes'].dtype, torch.bfloat16)
        out['prompt_shapes'].sum().backward()
        self.assertIsNone(gt['prompt_shapes'].grad)
        self.assertTrue(torch.equal(pred['prompt_shapes'].grad, torch.ones_like(pred['prompt_shapes'])))
