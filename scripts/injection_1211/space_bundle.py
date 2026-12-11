"""Inventory the training rsync package and relocate it on the receiving machine."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from relocate_zarr import relocate


def read(path):
    return json.loads(path.read_text())


def prepare(args):
    data, val, weight = (p.resolve(strict=True) for p in (args.data, args.validation, args.weight))
    config = read(data / "build_config.json")
    summary = read(data / "build_summary.json")
    family = args.family
    if (config["family"] != family or config["scenes"] or config["bands"] or
            summary["failures"] or not summary["completed"] or
            len(summary["completed"]) != len(read(data / "task_plan.json"))):
        raise ValueError(f"{family} generation is incomplete or restricted to selected fields/bands")
    roots = [Path(p) / "compressed_zarr" for p in config["source_roots"]]
    base, = [p.resolve(strict=True) for p in roots if (p / ("hsc" if family == "hsc" else "abell")).is_dir()]
    index = data / "zarr"
    if {p.name for p in index.iterdir()} != ({"abell", "cosmos"} if family == "space" else {"hsc"}):
        raise ValueError(f"Unexpected base index at {index}")
    sizes = {}
    for link in index.rglob("*.zarr.zip"):
        archive = link.resolve(strict=True)
        if not link.is_symlink() or not archive.is_relative_to(base) or not archive.is_file():
            raise ValueError(f"Unexpected base archive: {link}")
        sizes[str(archive)] = archive.stat().st_size
    if not sizes:
        raise ValueError("Empty base archive inventory")
    files = {index, weight, data / f"splits/{family}_train.txt", data / f"splits/{family}_val.txt",
             val / f"{family}_val_injected.txt"}
    selection = val / f"{family}_val_injected.txt"
    if family == "space":
        selection = val / "space_val_versions.tsv"
        files.update((selection, val / "space_val_realized.json"))
    for manifest, field, root in [(data / "variants_manifest.json", "variants", data),
                                  (val / f"{family}_val_variants.json", "records", val)]:
        entries = read(manifest)[field]
        if not entries:
            raise ValueError(f"Empty injection manifest: {manifest}")
        files.add(manifest)
        for entry in entries:
            if str(Path(entry["source"]).resolve(strict=True)) not in sizes:
                raise ValueError(f"Missing indexed base for {entry['path']}")
            overlay = Path(entry["path"]).resolve(strict=True)
            if not overlay.is_relative_to(root) or not (overlay / ".zattrs").is_file():
                raise ValueError(f"Invalid overlay: {overlay}")
            files.update((overlay, overlay.with_name(overlay.name + "_manifest.json")))
    for path in files:
        if not path.exists() or (path.is_file() and not path.stat().st_size):
            raise ValueError(f"Missing or empty package dependency: {path}")
    signatures = {str(path): sha256(path.read_bytes()).hexdigest() for path in
                  (data / "build_config.json", data / "variants_manifest.json",
                   data / f"splits/{family}_train.txt", data / f"splits/{family}_val.txt",
                   selection, val / f"{family}_val_variants.json")}
    files.update(map(Path, sizes))
    args.inventory.write_bytes(b"".join(bytes(p.relative_to("/")) + b"\0" for p in sorted(files)))
    args.receipt.write_text(json.dumps(dict(run_id=args.run_id, data=str(data), validation=str(val),
        weight=str(weight), weight_size=weight.stat().st_size, base=str(base), archives=sizes,
        source_manifest_hashes=signatures, **({"family": family} if family != "space" else {})), sort_keys=True) + "\n")
    print(f"{family} package: {len(sizes)} base archives ({sum(sizes.values()) / 2**30:.2f} GiB), "
          f"{len(files) - len(sizes)} additional files/directories", flush=True)


def activate(args):
    ready = args.ready.resolve(strict=True)
    receipt = read(ready / "bundle.json")
    if receipt["run_id"] != args.run_id:
        raise ValueError("Received package run ID does not match watcher")
    family = receipt.get("family", "space")
    if family != args.family:
        raise ValueError("Bundle family does not match")
    files = ready / "files"

    def destination(name):
        path = Path(name)
        if not path.is_absolute() or ".." in path.parts:
            raise ValueError(f"Invalid package path: {name}")
        return files / path.relative_to("/")

    data, val, weight = (destination(receipt[k]) for k in ("data", "validation", "weight"))
    for name, size in [*receipt["archives"].items(), (receipt["weight"], receipt["weight_size"])]:
        if destination(name).stat().st_size != size:
            raise ValueError(f"Incomplete transferred file: {name}")
    required = [data / f"splits/{family}_train.txt", data / f"splits/{family}_val.txt", val / f"{family}_val_injected.txt"]
    if family == "space":
        required.append(val / "space_val_versions.tsv")
    for path in required:
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing split or validation selection: {path}")
    mappings = [(Path(receipt[k]), destination(receipt[k])) for k in ("base", "data", "validation")]
    relocate(data, [data / "variants_manifest.json", val / f"{family}_val_variants.json"], mappings, True)
    for name, target in [("train_data", data), ("validation", val), ("sam_vit_b.pth", weight)]:
        link = ready / name
        if not link.is_symlink():
            link.symlink_to(target.relative_to(ready))
        elif link.resolve(strict=True) != target:
            raise ValueError(f"Inconsistent package link: {link}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    for field in ("data", "validation", "weight", "inventory", "receipt"):
        p.add_argument("--" + field, type=Path, required=True)
    a = sub.add_parser("activate")
    a.add_argument("--ready", type=Path, required=True)
    for cmd in (p, a):
        cmd.add_argument("--family", choices=("space", "hsc"), default="space")
        cmd.add_argument("--run-id", required=True)
    args = parser.parse_args()
    (prepare if args.command == "prepare" else activate)(args)
