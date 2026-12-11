"""Rebase the paths in a copied training/validation package on the destination host."""
import argparse
import json
import os
from pathlib import Path


def read(path):
    try:
        content = path.read_bytes()
    except FileNotFoundError:
        # On Rubin's NFS mount, a newly published file can give ENOENT
        # until readdir refreshes the containing directory.
        if path.name not in os.listdir(path.parent):
            raise
        content = path.read_bytes()
    return json.loads(content)


def relocate(data, manifests, mappings, apply):
    json_edits, link_edits = {}, {}
    overlays = {}
    base_archives = set()
    if not (data / 'zarr').is_dir():
        raise ValueError(f'Missing base Zarr index at {data / "zarr"}')

    def mapped(value, *, must_exist=True):
        path = Path(value)
        if not path.is_absolute():
            raise ValueError(f'Expected an absolute reference: {path}')
        for old, new in mappings:
            if path.is_relative_to(old):
                path = new / path.relative_to(old)
                break
        return path.resolve(strict=must_exist)

    def update_json(path, obj):
        if read(path) != obj:
            json_edits[path] = obj

    for manifest in manifests:
        doc = read(manifest)
        if doc.get('schema') == 'train_injection_variants_v1':
            entries = doc['variants']
            if 'split_dir' in doc:
                doc['split_dir'] = str(data / 'splits')
            if 'base_roots' in doc:
                # These roots are provenance for the generation recipe.
                doc['base_roots'] = [str(mapped(p, must_exist=False)) for p in doc['base_roots']]
        elif doc.get('schema') == 'fixed_validation_injections_v1':
            entries = doc['records']
        else:
            raise ValueError(f'Unrecognized injection manifest: {manifest}')
        for entry in entries:
            source = mapped(entry['source'])
            target = mapped(entry['path'])
            destinations = [data, manifest.parent, *(new.resolve() for _, new in mappings)]
            if not any(target.is_relative_to(root) for root in destinations):
                raise ValueError(f'Overlay outside the supplied destination directories: {target}')
            base_archives.add(source)
            entry.update(source=str(source), path=str(target))
            identity = source, entry['variant_id']
            if target in overlays:
                if overlays[target] != identity:
                    raise ValueError(f'Manifests disagree on the identity of {target}')
                continue
            attrs_path = target / '.zattrs'
            marker = target.with_name(target.name + '_manifest.json')
            attrs, receipt = read(attrs_path), read(marker)
            descriptor = attrs['cellect_overlay']
            for meta in (descriptor, receipt):
                if (meta.get('format') != 'cellect-zarr-overlay-v1' or
                    meta.get('variant_id') != entry['variant_id'] or mapped(meta['source']) != source):
                    raise ValueError(f'Overlay identity mismatch at {target}')
                meta['source'] = str(source)
            receipt['output'] = str(target)
            update_json(attrs_path, attrs)
            update_json(marker, receipt)
            overlays[target] = identity
        update_json(manifest, doc)

    linked_sources = set()
    for base_dir, dirs, files in os.walk(data / 'zarr', followlinks=False):
        for name in dirs + files:
            link = Path(base_dir) / name
            if link.is_symlink():
                target = link.readlink()
                absolute = (link.parent / target) if not target.is_absolute() else target
                canonical = mapped(absolute)
                linked_sources.add(canonical)
                if not link.exists() or link.resolve() != canonical:
                    link_edits[link] = canonical
            elif name.endswith(('.zarr', '.zarr.zip')):
                linked_sources.add(link.resolve())
    missing = base_archives - linked_sources
    if missing:
        raise ValueError(f'{len(missing)} overlay source(s) absent from base index; first: {min(missing)}')
    print(f'Checked {len(manifests)} manifest(s), {len(overlays)} overlay(s), '
          f'{len(linked_sources)} base index targets. '
          f'{len(json_edits)} JSON and {len(link_edits)} link update(s).')
    if apply:
        # All references were validated before changing any metadata.
        for path, ref in {**link_edits, **json_edits}.items():
            tmp = path.with_name(f'.{path.name}.relocate-{os.getpid()}')
            try:
                if isinstance(ref, Path):
                    tmp.symlink_to(ref)
                else:
                    tmp.write_text(json.dumps(ref, ensure_ascii=False, indent=2) + '\n')
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', required=True, type=Path, help='Copied training root with zarr/ and splits/')
    ap.add_argument('--manifest', action='append', type=Path, default=[],
                    help='Additional training or fixed validation manifest (repeatable)')
    ap.add_argument('--map', action='append', required=True, metavar='OLD=NEW')
    ap.add_argument('--apply', action='store_true', help='Update paths after checking every dependency')
    args = ap.parse_args()
    mappings = []
    for value in args.map:
        old, sep, new = value.partition('=')
        if not sep or not Path(old).is_absolute() or not Path(new).is_absolute():
            ap.error('--map requires two absolute prefixes joined by =')
        if Path(new).is_relative_to(old) and Path(new) != Path(old):
            ap.error('A target nested inside its old prefix makes repeated relocation ambiguous')
        mappings.append((Path(old), Path(new)))
    mappings.sort(key=lambda pair: len(pair[0].parts), reverse=True)
    data = args.data.resolve(strict=True)
    manifests = [data / 'variants_manifest.json', *(p.resolve(strict=True) for p in args.manifest)]
    relocate(data, list(dict.fromkeys(manifests)), mappings, args.apply)


if __name__ == '__main__':
    main()
