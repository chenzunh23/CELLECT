"""Render one saved probe snapshot, without model/checkpoint/GPU access."""
import argparse
from pathlib import Path
import json
import numpy as np


def render(source, output, prompt=0, band=0):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with np.load(source, allow_pickle=False) as data:
        meta = json.loads(str(data['metadata']))
        with np.load(Path(source).parent / str(data['input_reference']), allow_pickle=False) as inputs:
            image = inputs['image']
        if image.ndim == 4:
            image = image[band]
        image = image.transpose(1, 2, 0)
        lo, hi = np.nanpercentile(image, [1, 99])
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        axes = axes.ravel()
        axes[0].imshow(np.clip((image-lo)/max(hi-lo, 1e-6), 0, 1), origin='lower')
        axes[0].set_title('input (1–99% display stretch)')
        axes[1].imshow(data['score'][band], vmin=0, vmax=1, origin='lower')
        axes[1].set_title('sigmoid / normalized expectation')
        axes[2].imshow(data['confidence_level'][band], origin='lower')
        axes[2].set_title('confidence argmax level')
        if 'shape' in data:
            axes[3].imshow(data['shape'][band, 0], origin='lower')
        axes[3].set_title('shape channel 0 (raw)')
        axes[4].imshow(data['detection_score'][band], origin='lower')
        for i, threshold in enumerate(meta['thresholds']):
            xy = data[f't{i}_band{band}_centers']
            axes[4].scatter(xy[:, 0], xy[:, 1], s=15, facecolors='none',
                            edgecolors=f'C{i%10}', label=str(threshold))
        axes[4].legend(title='requested threshold')
        axes[4].set_title('detector score + centers')
        for candidate in range(3):
            axis = axes[5+candidate]
            if 'candidate_mask_logits' in data and prompt < len(data['candidate_mask_logits']):
                mask = data['candidate_mask_logits'][prompt, candidate]
                height, width = image.shape[:2]
                axis.imshow(mask > 0, origin='lower', extent=(-.5,width-.5,-.5,height-.5), interpolation='nearest')
                x, y = data['mask_centers'][prompt]
                radius = 32
                if 'mask_boxes' in data:
                    box = data['mask_boxes'][prompt]
                    radius = max(16, min(128, max(box[2]-box[0], box[3]-box[1])*.75))
                axis.set_xlim(max(-.5,x-radius), min(width-.5,x+radius))
                axis.set_ylim(max(-.5,y-radius), min(height-.5,y+radius))
                axis.scatter([x], [y], marker='+', color='red', s=30)
                selected = int(data['selected_candidate'][prompt]) == candidate
                axis.set_title(f'prompt {prompt} token {candidate}{" SELECTED" if selected else ""}\n'
                    f'native {mask.shape[1]}×{mask.shape[0]}; IoU={data["candidate_mask_iou"][prompt,candidate]:.3f}')
            else:
                axis.set_title('no decoded prompt (cap / no peaks / no SAM)')
        for axis in axes:
            axis.set_axis_off()
        fig.suptitle(f'{meta["phase"]} epoch {meta["epoch"]}: {meta["probe"]}')
        fig.tight_layout()
        fig.savefig(output, dpi=120)
        plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--prompt', type=int, default=0)
    parser.add_argument('--band', type=int, default=0)
    args = parser.parse_args()
    render(args.snapshot, args.output or args.snapshot.with_suffix('.png'), args.prompt, args.band)
