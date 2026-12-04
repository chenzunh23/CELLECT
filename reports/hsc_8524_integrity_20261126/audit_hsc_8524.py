import argparse
import csv
import gc
import hashlib
import json
import re
import time
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from astropy.io import fits


ROOT = Path('/data/czh23/Subaru_products/8524')
KINDS = ('calexp', 'meas', 'det', 'det_bkgd')
TYPE_BYTES = {'L': 1, 'B': 1, 'I': 2, 'J': 4, 'K': 8, 'A': 1, 'E': 4, 'D': 8, 'C': 8, 'M': 16}


def inspect_file(path_string):
    path = Path(path_string)
    band, patch = path.parent.parent.name, path.parent.name
    kind = path.name.split('-')[0]
    size = path.stat().st_size
    row = dict(path=str(path.relative_to(ROOT)), band=band, patch=patch, kind=kind,
               size=size, errors=[], warnings=[], image_shapes=[], image_hdus_decoded=0,
               variable_columns_checked=0, checksum_cards=0, datasum_cards=0,
               meas_rows=None, footprint_ref_rows=None, heavy_rows=None, heavy_fraction=None)
    if path.name != f'{kind}-{band}-8524-{patch}.fits':
        row['errors'].append('filename does not match directory band/tract/patch')
    if size == 0 or size % 2880:
        row['errors'].append(f'file size is not a positive multiple of 2880: {size}')
    try:
        with warnings.catch_warnings(record=True) as emitted:
            warnings.simplefilter('always')
            with fits.open(path, memmap=True, lazy_load_hdus=False, ignore_missing_end=False,
                           do_not_scale_image_data=True) as hdul:
                row['hdu_count'] = len(hdul)
                hdul.verify('exception')
                declared_end = max(h.fileinfo()['datLoc'] + h.fileinfo()['datSpan'] for h in hdul)
                row['declared_end'] = declared_end
                if declared_end != size:
                    row['errors'].append(f'physical size {size} differs from declared HDU end {declared_end}')
                for index, hdu in enumerate(hdul):
                    if 'CHECKSUM' in hdu.header:
                        row['checksum_cards'] += 1
                        if hdu.verify_checksum() != 1:
                            row['errors'].append(f'HDU {index}: CHECKSUM mismatch')
                    if 'DATASUM' in hdu.header:
                        row['datasum_cards'] += 1
                        if hdu.verify_datasum() != 1:
                            row['errors'].append(f'HDU {index}: DATASUM mismatch')
                    if isinstance(hdu, (fits.CompImageHDU, fits.ImageHDU)) and hdu.header.get('NAXIS', 0):
                        # Decode every compressed image tile, not just a corner sample.
                        array = hdu.data
                        if array is None:
                            row['errors'].append(f'HDU {index}: image data absent')
                        else:
                            row['image_shapes'].append(list(array.shape))
                            row['image_hdus_decoded'] += 1
                        del array
                    if isinstance(hdu, fits.BinTableHDU):
                        table_bytes = hdu.header['NAXIS1'] * hdu.header['NAXIS2']
                        heap_start = hdu.header.get('THEAP', table_bytes)
                        heap_size = table_bytes + hdu.header.get('PCOUNT', 0) - heap_start
                        if heap_size < 0:
                            row['errors'].append(f'HDU {index}: invalid THEAP/PCOUNT')
                        for column_index, column in enumerate(hdu.columns):
                            match = re.fullmatch(r'(\d*)([PQ])([LXBIJKAEDCM])(?:\(\d*\))?', str(column.format))
                            if not match:
                                continue
                            descriptors = np.recarray.field(hdu.data, column_index).reshape(-1, 2)
                            lengths, offsets = descriptors[:, 0], descriptors[:, 1]
                            count_bad = int(np.count_nonzero((lengths < 0) | (offsets < 0)))
                            # Check every variable-length array descriptor against the physical heap.
                            valid = (lengths >= 0) & (offsets >= 0)
                            lengths_ok, offsets_ok = lengths[valid], offsets[valid]
                            if match.group(3) == 'X':
                                required = (lengths_ok + 7) // 8
                            else:
                                required = lengths_ok * TYPE_BYTES[match.group(3)]
                            count_bad += int(np.count_nonzero((required > heap_size) | (offsets_ok > heap_size - required)))
                            if count_bad:
                                row['errors'].append(f'HDU {index} {column.name}: {count_bad} out-of-bounds heap descriptor(s)')
                            row['variable_columns_checked'] += 1
                if kind == 'calexp':
                    if len(row['image_shapes']) < 3:
                        row['errors'].append('calexp has fewer than 3 science/mask/variance image planes')
                    elif len({tuple(s) for s in row['image_shapes'][:3]}) != 1:
                        row['errors'].append('calexp image/mask/variance shapes differ')
                if kind in ('meas', 'det') and len(hdul) > 1:
                    row['meas_rows'] = int(hdul[1].header.get('NAXIS2', 0))
                if kind == 'meas':
                    if len(hdul) < 7:
                        row['errors'].append('meas lacks the expected 7 HDUs')
                    else:
                        refs = int(hdul[3].header.get('NAXIS2', 0))
                        heavy = int(hdul[6].header.get('NAXIS2', 0))
                        row['footprint_ref_rows'], row['heavy_rows'] = refs, heavy
                        row['heavy_fraction'] = heavy / refs if refs else None
                        if heavy < 1:
                            row['warnings'].append('heavy-footprint table is empty')
                        if refs and heavy / refs < 0.05:
                            row['warnings'].append('heavy/reference row ratio below downloader threshold 0.05')
                        names = hdul[6].columns.names
                        if 'image' in names:
                            column_index = names.index('image')
                            descriptors = np.recarray.field(hdul[6].data, column_index)
                            if len(descriptors) and not np.any(descriptors[:, 0] > 0):
                                row['warnings'].append('all heavy-footprint image arrays are empty')
            row['warnings'].extend(str(w.message) for w in emitted)
    except Exception as exc:
        row['errors'].append(f'{type(exc).__name__}: {exc}')
    row['status'] = 'invalid' if row['errors'] else ('warning' if row['warnings'] else 'ok')
    gc.collect()
    return row


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    paths = sorted(ROOT.glob('*/*/*.fits'))
    rows = []
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(inspect_file, str(p)): p for p in paths}
        for i, future in enumerate(as_completed(futures), 1):
            row = future.result()
            rows.append(row)
            if row['errors']:
                print('INVALID', row['path'], '; '.join(row['errors']), flush=True)
            if i % 50 == 0 or i == len(paths):
                print(f'Audited {i}/{len(paths)} files; invalid={sum(bool(r["errors"]) for r in rows)}; elapsed={time.monotonic()-start:.1f}s', flush=True)
    rows.sort(key=lambda r: r['path'])
    missing_files, missing_directories, bands = [], [], []
    for band in sorted(p for p in ROOT.iterdir() if p.is_dir()):
        dirs = sorted(p for p in band.iterdir() if p.is_dir() and re.fullmatch(r'[0-8],[0-8]', p.name))
        band_rows = [r for r in rows if r['band'] == band.name]
        for patch in (f'{x},{y}' for x in range(9) for y in range(9)):
            if not (band / patch).is_dir():
                missing_directories.append(dict(band=band.name, patch=patch, status='coverage_not_verified'))
        for patch in dirs:
            for kind in KINDS:
                path = patch / f'{kind}-{band.name}-8524-{patch.name}.fits'
                if not path.is_file():
                    missing_files.append(dict(band=band.name, patch=patch.name, kind=kind, path=str(path.relative_to(ROOT))))
        bands.append(dict(band=band.name, patch_dirs=len(dirs), file_counts=dict(Counter(r['kind'] for r in band_rows)),
                          size_bytes=sum(r['size'] for r in band_rows), invalid=sum(bool(r['errors']) for r in band_rows),
                          warnings=sum(bool(r['warnings']) for r in band_rows)))
    partials = []
    for p in sorted(ROOT.rglob('*.part')):
        target = p.with_suffix('')
        row = dict(path=str(p.relative_to(ROOT)), size=p.stat().st_size, final_exists=target.is_file())
        if target.is_file():
            row['final_size'] = target.stat().st_size
            if row['size'] == row['final_size']:
                row['identical_to_final'] = digest(p) == digest(target)
        partials.append(row)
    summary = dict(root=str(ROOT), audited_at=datetime.now(timezone.utc).isoformat(), files=len(rows),
                   size_bytes=sum(r['size'] for r in rows), bands=bands,
                   status_counts=dict(Counter(r['status'] for r in rows)),
                   image_hdus_fully_decoded=sum(r['image_hdus_decoded'] for r in rows),
                   variable_columns_checked=sum(r['variable_columns_checked'] for r in rows),
                   checksum_cards=sum(r['checksum_cards'] for r in rows), datasum_cards=sum(r['datasum_cards'] for r in rows),
                   missing_files_in_existing_patches=missing_files, absent_patch_directories=missing_directories,
                   partial_files=partials,
                   invalid_files=[{'path':r['path'],'errors':r['errors']} for r in rows if r['errors']],
                   warning_files=[{'path':r['path'],'warnings':r['warnings']} for r in rows if r['warnings']],
                   elapsed_seconds=round(time.monotonic()-start, 1),
                   limitations=['No remote authenticated file manifest, Content-Length or upstream hash comparison.',
                                'Whole missing narrow-band patch directories need coverage verification.',
                                'Without upstream checksums, valid numerical values cannot establish byte-for-byte identity.'])
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    with (args.output/'files.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        columns = ['path','band','patch','kind','size','status','hdu_count','declared_end','image_hdus_decoded',
                   'variable_columns_checked','checksum_cards','datasum_cards','meas_rows','footprint_ref_rows','heavy_rows','heavy_fraction','errors','warnings']
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            row = dict(row)
            row['errors'] = ' | '.join(row['errors'])
            row['warnings'] = ' | '.join(row['warnings'])
            writer.writerow(row)
    print('SUMMARY', json.dumps({k:summary[k] for k in ['files','size_bytes','status_counts','image_hdus_fully_decoded','variable_columns_checked','checksum_cards','elapsed_seconds']}, ensure_ascii=False), flush=True)
    print('REPORT',args.output,flush=True)


if __name__ == '__main__':
    main()
