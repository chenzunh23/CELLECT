import csv
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm, ListedColormap
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy import ndimage


ROOT = Path('/data/czh23/Subaru_products/8524/NB0387/8,8')
OUT = Path('/home/czh23/CELLECT/reports/nb0387_8524_8_8_mask_20261126')
OUT.mkdir(parents=True, exist_ok=True)
with fits.open(ROOT/'calexp-NB0387-8524-8,8.fits', memmap=False) as hdul:
    image = np.asarray(hdul[1].data, dtype=np.float32)
    mask = np.asarray(hdul[2].data, dtype=np.uint32)
    variance = np.asarray(hdul[3].data, dtype=np.float32)
    header = hdul[1].header.copy()
    planes = {key[3:]: int(value) for key, value in hdul[2].header.items() if key.startswith('MP_')}

height, width = image.shape
total = image.size
flags = {name: (mask & (1 << bit)) != 0 for name, bit in planes.items()}
covered = ~flags['NO_DATA']
finite = np.isfinite(image)
positive_variance = np.isfinite(variance) & (variance > 0)
coverage_valid = covered & finite & positive_variance
without_bright = coverage_valid & ~flags['BRIGHT_OBJECT']
basic_names = ['NO_DATA', 'BAD', 'SAT', 'INTRP', 'CR', 'EDGE', 'UNMASKEDNAN', 'BRIGHT_OBJECT']
basic_bad = ~finite | ~positive_variance
for name in basic_names:
    basic_bad |= flags[name]
candidate = ~basic_bad

def stats(region):
    count = int(np.count_nonzero(region))
    return dict(count=count, percent=100.0 * count / total)

rows = []
for name, bit in sorted(planes.items(), key=lambda x: x[1]):
    region = flags[name]
    rows.append(dict(flag=name, bit=bit, bit_value=1 << bit,
                     pixels=int(np.count_nonzero(region)), percent=100.0 * region.mean(),
                     covered_pixels=int(np.count_nonzero(region & covered)),
                     percent_of_covered=100.0 * np.count_nonzero(region & covered) / np.count_nonzero(covered),
                     nodata_overlap_pixels=int(np.count_nonzero(region & flags['NO_DATA']))))

parent_id = 37490082332020553
parent_mask = np.zeros(image.shape, dtype=bool)
with fits.open(ROOT/'meas-NB0387-8524-8,8.fits', memmap=True, lazy_load_hdus=False) as hdul:
    source = hdul[1].data
    parent = source[source['id'] == parent_id][0]
    index = hdul[2].data
    footprint_id = int(parent['footprint'])
    entry = index[(index['id'] == footprint_id) & (index['cat.archive'] == 1)][0]
    spanset_id = int(hdul[3].data['id'][int(entry['row0'])])
    entry = index[index['id'] == spanset_id][0]
    span_table = hdul[int(entry['cat.archive']) + 2].data
    spans = span_table[int(entry['row0']):int(entry['row0']) + int(entry['nrows'])]
    x_origin = int(-header.get('LTV1', 0))
    y_origin = int(-header.get('LTV2', 0))
    span_area = 0
    for span in spans:
        y, x0, x1 = int(span['y']) - y_origin, int(span['x0']) - x_origin, int(span['x1']) - x_origin
        span_area += x1 - x0 + 1
        if 0 <= y < height:
            parent_mask[y, max(0, x0):min(width, x1 + 1)] = True
    ra, dec = math.degrees(float(parent['coord_ra'])), math.degrees(float(parent['coord_dec']))
    source_xy = WCS(header).all_world2pix([[ra, dec]], 0)[0].tolist()

parent_count = int(parent_mask.sum())
parent_info = dict(parent_id=parent_id, span_area=span_area, on_patch_pixels=parent_count,
                   ra_deg=ra, dec_deg=dec, local_pixel_xy=source_xy,
                   mask_percentages={name:100.0*np.count_nonzero(parent_mask & flags[name])/max(1,parent_count)
                                     for name in planes})

block = 100
grid_rows = []
for y0 in range(0, height, block):
    for x0 in range(0, width, block):
        s = np.s_[y0:min(height,y0+block), x0:min(width,x0+block)]
        grid_rows.append(dict(x0=x0, y0=y0, size=block,
                              no_data_percent=100.0*flags['NO_DATA'][s].mean(),
                              bright_object_percent=100.0*flags['BRIGHT_OBJECT'][s].mean(),
                              interpolated_percent=100.0*flags['INTRP'][s].mean(),
                              candidate_percent=100.0*candidate[s].mean()))

labels, number = ndimage.label(candidate)
areas = np.bincount(labels.ravel())
areas[0] = 0
largest_id = int(areas.argmax()) if number else 0
largest_count = int(areas[largest_id]) if number else 0
if largest_id:
    slices = ndimage.find_objects(labels, max_label=number)[largest_id-1]
    largest_bbox = [slices[1].start, slices[0].start, slices[1].stop, slices[0].stop]
else:
    largest_bbox = None
del labels

summary = dict(input=str(ROOT/'calexp-NB0387-8524-8,8.fits'), shape=list(image.shape), pixels=total,
               local_origin_xy=[x_origin,y_origin], mask_planes=planes, flags=rows,
               finite_image=stats(finite), finite_positive_variance=stats(positive_variance),
               coverage_valid=stats(coverage_valid), covered_without_bright_object=stats(without_bright),
               basic_exclusion_flags=basic_names, candidate_pixels=stats(candidate),
               largest_connected_candidate=dict(pixels=largest_count, percent=100.0*largest_count/total,
                                                local_bbox_xyxy=largest_bbox),
               nodata_inside_intrp=int(np.count_nonzero(flags['NO_DATA'] & flags['INTRP'])),
               giant_parent=parent_info,
               notes=['Flag fractions are nonexclusive and cannot be added.',
                      'Candidate pixels describe only the stated mask/finite-value cuts, not guaranteed scientific quality.',
                      'Mask bit positions come from this file MP_* header cards.',
                      'DETECTED, CLIPPED, REJECTED and INEXACT_PSF are reported separately, not automatically counted as invalid.'])
(OUT/'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False))
with (OUT/'mask_flags.csv').open('w', newline='', encoding='utf-8-sig') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
with (OUT/'grid_100px.csv').open('w', newline='', encoding='utf-8-sig') as f:
    writer = csv.DictWriter(f, fieldnames=list(grid_rows[0])); writer.writeheader(); writer.writerows(grid_rows)

def draw_footprint(ax):
    ax.contour(parent_mask[::4,::4], levels=[0.5], colors=['#00e5ff'], linewidths=0.7,
               origin='lower', extent=[0,width,0,height])

sample = image[coverage_valid & ~flags['BRIGHT_OBJECT']]
vmin,vmax = np.percentile(sample,[0.5,99.7])
norm = AsinhNorm(linear_width=max(0.03,(vmax-vmin)/30), vmin=vmin, vmax=vmax)
fig, axes = plt.subplots(2,3,figsize=(15,10),constrained_layout=True)
ax=axes[0,0]
ax.imshow(image,origin='lower',cmap='gray',norm=norm,extent=[0,width,0,height],interpolation='nearest')
draw_footprint(ax);ax.set_title('Science image (asinh); cyan: giant parent')
panels=[(axes[0,1],flags['NO_DATA'],'NO_DATA','#d62f53'),
        (axes[0,2],flags['INTRP'],'INTRP','#d78320'),
        (axes[1,0],flags['BRIGHT_OBJECT'],'BRIGHT_OBJECT','#8d4cc4'),
        (axes[1,1],flags['DETECTED'],'DETECTED (not a bad-pixel flag)','#3366bb'),
        (axes[1,2],candidate,'Pass basic mask cuts','#27814a')]
for ax,data,title,color in panels:
    ax.imshow(data,origin='lower',cmap=ListedColormap(['#f3f3f3',color]),vmin=0,vmax=1,
              extent=[0,width,0,height],interpolation='nearest')
    draw_footprint(ax)
    ax.set_title(f'{title}: {100*data.mean():.2f}%')
for ax in axes.ravel():
    ax.set_xlabel('Local x [pixel]');ax.set_ylabel('Local y [pixel]')
fig.suptitle('NB0387 | tract 8524 | patch 8,8 | 4100 x 4100 pixels\nColored pixels = condition true; cyan outline = 1,184,409-pixel blend footprint',fontsize=15)
fig.savefig(OUT/'mask_overview.png',dpi=160)
fig.savefig(OUT/'mask_overview.pdf')
plt.close(fig)

ordered=sorted(rows,key=lambda r:r['percent'],reverse=True)
fig,ax=plt.subplots(figsize=(10,7),constrained_layout=True)
y=np.arange(len(ordered))
bars=ax.barh(y,[r['percent'] for r in ordered],color=['#d62f53' if r['flag']=='NO_DATA' else '#597da8' for r in ordered])
ax.set_yticks(y,[r['flag'] for r in ordered]);ax.invert_yaxis();ax.set_xlim(0,46)
for bar,row in zip(bars,ordered):ax.text(bar.get_width()+.4,bar.get_y()+bar.get_height()/2,f'{row["percent"]:.3f}%',va='center',fontsize=9)
ax.set_xlabel('Percent of all patch pixels (flags may overlap)')
ax.set_title('NB0387 / 8524 / 8,8: pixel-mask flag fractions')
fig.savefig(OUT/'flag_fractions.png',dpi=160);plt.close(fig)

fig,axes=plt.subplots(1,3,figsize=(15,5),constrained_layout=True)
for ax,key,title in zip(axes,['no_data_percent','bright_object_percent','candidate_percent'],['NO_DATA','BRIGHT_OBJECT','Pass basic mask cuts']):
    grid=np.array([r[key] for r in grid_rows]).reshape(height//block,width//block)
    m=ax.imshow(grid,origin='lower',vmin=0,vmax=100,cmap='magma' if key!='candidate_percent' else 'viridis',extent=[0,width,0,height],interpolation='nearest')
    ax.set_title(title+' (100 x 100 pixel bins)');ax.set_xlabel('Local x');ax.set_ylabel('Local y')
fig.colorbar(m,ax=axes.ravel().tolist(),label='Pixel fraction [%]',shrink=.75)
fig.savefig(OUT/'coverage_grid.png',dpi=160);plt.close(fig)
print(json.dumps({k:summary[k] for k in ['coverage_valid','covered_without_bright_object','candidate_pixels','largest_connected_candidate','giant_parent']},indent=2))
print('REPORT',OUT)
