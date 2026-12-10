"""Attach sparse injection rounds to records already assigned to training."""
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path

from astro_train_zarr_data import _parse_zarr_uri
from utils.cold_zarr import read_zarr_store_attrs
from utils.zarr_overlay_store import FORMAT


def expand_training_variants(records, manifests):
    by_store = defaultdict(dict)
    for rec in records:
        store, index = _parse_zarr_uri(rec.image_paths[0])
        by_store[str(store)][index] = rec

    expanded = list(records)
    seen = set()
    for manifest in manifests:
        payload = json.loads(Path(manifest).read_text())
        if (payload.get("schema") != "train_injection_variants_v1"
                or payload.get("evaluation") != "base_only"):
            raise ValueError(f"Unsupported training augmentation manifest: {manifest}")
        added = 0
        for entry in sorted(payload["variants"], key=lambda e: (e["source"], e["variant_id"])):
            source = entry["source"]
            if source not in by_store:
                continue
            variant = entry["variant_id"]
            path = Path(entry["path"]).resolve(strict=True)
            attrs = read_zarr_store_attrs(path)
            descriptor = attrs.get("cellect_overlay", {})
            if (descriptor.get("format") != FORMAT or descriptor.get("variant_id") != variant
                    or descriptor.get("source") != source
                    or not path.with_name(path.name + "_manifest.json").is_file()):
                raise ValueError(f"Incomplete or mismatched overlay: {path}")
            for index in sorted(entry["training_indices"]):
                if type(index) is not int or not 0 <= index < attrs["num_samples"]:
                    raise ValueError(f"Invalid sample index {index} in {path}")
                original = by_store[source].get(index)
                if original is None:
                    continue
                identity = (source, index, variant)
                if identity in seen:
                    raise ValueError(f"Duplicate injection round for {original.name}: {variant}")
                seen.add(identity)
                expanded.append(replace(original, name=f"{original.name}/augmentation={variant}",
                                        image_paths=(f"zarr://{path}#{index}",)))
                added += 1
        if not added:
            raise ValueError(f"No changed samples matched the selected training records: {manifest}")
    return expanded


def select_validation_variants(records, manifest, selection, *, require_all=True):
    """Replace only explicitly named validation records in their original order."""
    names = {line.partition("#")[0].strip() for line in Path(selection).read_text().splitlines()} - {""}
    if not names:
        raise ValueError(f"No validation records selected in {selection}")
    payload = json.loads(Path(manifest).read_text())
    if payload.get("schema") != "fixed_validation_injections_v1":
        raise ValueError(f"Unsupported fixed validation manifest: {manifest}")
    entries = {item["name"]: item for item in payload["records"]}
    if len(entries) != len(payload["records"]) or names - entries.keys():
        raise ValueError(f"Duplicate manifest entries or unknown validation names: {sorted(names - entries.keys())}")
    available = {rec.name for rec in records}
    if require_all and names - available:
        raise ValueError(f"Injection selection outside current validation split: {sorted(names - available)[:5]}")
    replaced = []
    checked = {}
    for rec in records:
        if rec.name not in names:
            replaced.append(rec)
            continue
        entry = entries[rec.name]
        src, index = _parse_zarr_uri(rec.image_paths[0])
        target = Path(entry["path"])
        if entry["source"] != str(src) or index != entry["index"]:
            raise ValueError(f"Validation source/index mismatch for {rec.name}")
        if target not in checked:
            if not target.with_name(target.name + "_manifest.json").is_file():
                raise ValueError(f"Incomplete validation overlay: {target}")
            attrs = read_zarr_store_attrs(target)
            checked[target] = (attrs.get("cellect_overlay", {}), set(
                attrs.get("compact_injection", {}).get("summary", {}).get("changed_indices", [])))
        descriptor, changed = checked[target]
        if (descriptor.get("format") != FORMAT or descriptor.get("source") != str(src)
                or descriptor.get("variant_id") != entry["variant_id"] or index not in changed):
            raise ValueError(f"Validation overlay lacks the requested change for {rec.name}")
        replaced.append(replace(rec, image_paths=(f"zarr://{target.resolve()}#{index}",)))
    return replaced
