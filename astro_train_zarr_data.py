"""Zarr-backed Dataset adapter for AstroCELLECT training/evaluation."""

from __future__ import annotations

import json
import multiprocessing as mp
import random
import weakref
from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Dict, Iterator, Sequence

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset, IterableDataset, Sampler, get_worker_info

from astro_train_data import CutoutRecord, collate_cutouts
from utils.instance_mask_data import read_instance_targets, flip_instance_targets
from preprocessing.utils.grid_policy import is_gap_tile
from utils.cold_zarr import (cold_archive, is_cold_zarr, iter_zarr_stores,
                            read_zarr_file, read_zarr_store_attrs, zarr_store_stem)


def _decode_fixed_utf8(arr: np.ndarray) -> list[str]:
    out = []
    for row in np.asarray(arr, dtype=np.uint8):
        out.append(bytes(row).split(b"\0", 1)[0].decode("utf-8", errors="replace"))
    return out


def _infer_group_from_store_name(store: Path) -> str:
    stem = zarr_store_stem(store)
    if "__" not in stem:
        return ""
    suffix = stem.split("__", 1)[1]
    return suffix if suffix.startswith("group_") else ""


@dataclass(frozen=True)
class _ArrayMeta:
    shape: tuple[int, ...]
    chunks: tuple[int, ...]
    dtype: np.dtype


class PatchZarrReader:
    def __init__(self, root: Path) -> None:
        self.root = Path(root).expanduser().resolve()
        self.attrs = read_zarr_store_attrs(self.root)
        self._cold = is_cold_zarr(self.root)
        self._meta: Dict[str, _ArrayMeta] = {}
        self._presence: Dict[str, bool] = {}
        self._chunk_cache: Dict[str, tuple[int, np.ndarray]] = {}
        self._full_cache: Dict[str, np.ndarray] = {}

    def has_array(self, name: str) -> bool:
        if name not in self._presence:
            if self._cold:
                self._presence[name] = f"{name}/.zarray" in cold_archive(self.root).entries
            else:
                try:
                    read_zarr_file(self.root, f"{name}/.zarray")
                    self._presence[name] = True
                except FileNotFoundError:
                    self._presence[name] = False
        return self._presence[name]

    def meta(self, name: str) -> _ArrayMeta:
        cached = self._meta.get(name)
        if cached is not None:
            return cached
        raw = json.loads(read_zarr_file(self.root, f"{name}/.zarray"))
        if raw.get("compressor") or raw.get("filters"):
            raise ValueError(f"Unsupported underlying array codec: {self.root}/{name}; expected CELLECT raw v2")
        meta = _ArrayMeta(
            shape=tuple(int(v) for v in raw["shape"]),
            chunks=tuple(int(v) for v in raw["chunks"]),
            dtype=np.dtype(raw["dtype"]),
        )
        self._meta[name] = meta
        return meta

    def _read_chunk(self, name: str, index: Sequence[int]):
        key = name + "/" + ".".join(str(int(v)) for v in index)
        local_meta = self.root / name / ".zarray"
        if self.attrs.get("cellect_overlay") and local_meta.is_file():
            raw = json.loads(local_meta.read_bytes())
            if raw.get("cellect_fill_only") and not (self.root / key).is_file():
                meta = self.meta(name)
                shape = tuple(min(chunk, size - int(i)*chunk)
                              for size, chunk, i in zip(meta.shape, meta.chunks, index))
                return np.full(shape, raw.get("fill_value", 0), dtype=meta.dtype).tobytes()
        return read_zarr_file(self.root, key)

    def read_first_axis(self, name: str, idx: int) -> np.ndarray:
        if self.attrs.get("cellect_overlay") and not (self.root / name / ".zarray").is_file():
            source = Path(self.attrs["cellect_overlay"]["source"])
            result = _reader(str(source)).read_first_axis(name, idx)
            patch = self.root / ".sample_patches" / name / f"{int(idx)}.npz"
            if patch.is_file():
                with np.load(patch, allow_pickle=False) as delta:
                    if "encoding" not in delta:
                        result.reshape(-1)[delta["indices"]] = delta["values"]
                    elif str(delta["encoding"].item()) == "index-delta-xor-plane-v1":
                        indices = np.cumsum(delta["index_deltas"], dtype=np.uint64)
                        planes = delta["xor_planes"]
                        if (planes.shape != (result.dtype.itemsize, len(indices))
                                or (len(indices) and (indices[-1] >= result.size
                                    or np.any(indices[1:] <= indices[:-1])))):
                            raise ValueError(f"Invalid sparse XOR patch: {patch}")
                        raw = result.reshape(-1).view(np.uint8).reshape(-1, result.dtype.itemsize)
                        raw[indices] = np.bitwise_xor(raw[indices], planes.T)
                    else:
                        raise ValueError(f"Unsupported sparse patch encoding: {patch}")
            return result
        meta = self.meta(name)
        chunk0 = int(idx) // meta.chunks[0]
        local = int(idx) - chunk0 * meta.chunks[0]
        cached = self._chunk_cache.get(name)
        if cached is None or cached[0] != chunk0:
            chunk_index = (chunk0,) + tuple(0 for _ in meta.shape[1:])
            first = min(meta.chunks[0], meta.shape[0] - chunk0 * meta.chunks[0])
            chunk_shape = (first,) + meta.shape[1:]
            data = np.frombuffer(self._read_chunk(name, chunk_index), dtype=meta.dtype)
            # CELLECT writes a short edge chunk; also accept explicitly padded
            # v2 tails. This does not change the logical sample order.
            spatial_size = int(np.prod(meta.shape[1:], dtype=np.int64))
            if data.size == meta.chunks[0] * spatial_size:
                data = data[:first * spatial_size]
            data = data.reshape(chunk_shape)
            # Backfilled arrays can have a different chunk length from images.
            # Their chunk transitions must not evict unchanged image/label data.
            self._chunk_cache[name] = (chunk0, data)
        else:
            data = cached[1]
        return np.asarray(data[local]).copy()

    def clear_chunk_cache(self) -> None:
        self._chunk_cache.clear()

    def read_full_small(self, name: str) -> np.ndarray:
        cached = self._full_cache.get(name)
        if cached is not None:
            return cached
        meta = self.meta(name)
        if (self.attrs.get("cellect_overlay")
                and not (self.root / name / ".zarray").is_file()):
            source = _reader(str(Path(self.attrs["cellect_overlay"]["source"])))
            if (self.root / ".sample_patches" / name).is_dir() and 0 not in meta.shape:
                out = np.stack([self.read_first_axis(name, i) for i in range(meta.shape[0])])
            else:
                out = source.read_full_small(name)
            self._full_cache[name] = out
            return out
        if 0 in meta.shape:
            return np.zeros(meta.shape, dtype=meta.dtype)
        chunk = np.frombuffer(self._read_chunk(name, tuple(0 for _ in meta.shape)), dtype=meta.dtype).reshape(meta.shape)
        out = np.asarray(chunk).copy()
        self._full_cache[name] = out
        return out

    @cached_property
    def shape_source_aux(self) -> tuple[np.ndarray, np.ndarray | None]:
        """Read and validate immutable per-store eligibility/weight arrays once."""
        ids = self.read_full_small("shape_source_ids")
        weights = (self.read_full_small("shape_source_weights").astype(np.float32, copy=False)
                   if self.has_array("shape_source_weights") else np.ones(len(ids), np.float32))
        eligible = (self.read_full_small("shape_source_moment_eligible")
                    if self.has_array("shape_source_moment_eligible") else None)
        if eligible is not None and (eligible.shape != ids.shape or not np.isin(eligible, [0, 1]).all()):
            raise ValueError("Invalid source moment eligibility in Zarr store")
        if weights.shape != ids.shape or not np.isfinite(weights).all() or np.any(weights <= 0):
            raise ValueError("Invalid source weights in Zarr store")
        return weights, eligible


_READER_REGISTRY: "weakref.WeakValueDictionary[str, PatchZarrReader]" = weakref.WeakValueDictionary()


@lru_cache(maxsize=512)
def _reader(path: str) -> PatchZarrReader:
    reader = PatchZarrReader(Path(path))
    _READER_REGISTRY[str(Path(path).expanduser().resolve())] = reader
    return reader


def _clear_all_zarr_chunk_caches() -> None:
    for reader in list(_READER_REGISTRY.values()):
        reader.clear_chunk_cache()


def _zarr_uri(path: Path, idx: int) -> str:
    return f"zarr://{path.resolve()}#{int(idx)}"


def _parse_zarr_uri(uri: str) -> tuple[Path, int]:
    if not uri.startswith("zarr://") or "#" not in uri:
        raise ValueError(f"Invalid zarr URI: {uri}")
    path, idx = uri[len("zarr://") :].rsplit("#", 1)
    return Path(path), int(idx)


def _build_zarr_record_chunks(records: Sequence[CutoutRecord]) -> list[list[int]]:
    buckets: dict[tuple[str, int], list[int]] = {}
    for dataset_idx, rec in enumerate(records):
        store, sample_idx = _parse_zarr_uri(rec.image_paths[0])
        reader = _reader(str(store))
        chunk_tiles = int(reader.meta("images").chunks[0])
        chunk0 = int(sample_idx) // max(1, chunk_tiles)
        buckets.setdefault((str(store), chunk0), []).append(dataset_idx)
    return [sorted(values) for _key, values in sorted(buckets.items())]


def _pool_parent_chunk_tails(chunks, batch_size):
    """Keep full local chunks; combine short tails, pad only the final batch.

    Used only for newly generated stores explicitly requesting pool_pad_train.
    Padding repeats real samples (never adds fake images/labels).
    """
    full, tail = [], []
    for chunk in chunks:
        count = len(chunk) // batch_size * batch_size
        if count:
            full.append(chunk[:count])
        tail.extend(chunk[count:])
    for start in range(0, len(tail), batch_size):
        part = tail[start:start + batch_size]
        if len(part) < batch_size:
            donor = tail if tail else full[0]
            part = part + [donor[i % len(donor)] for i in range(batch_size - len(part))]
        full.append(part)
    return full


def _new_parent_tail_policy(records):
    stores = {_parse_zarr_uri(r.image_paths[0])[0] for r in records}
    return bool(stores) and all(_reader(str(p)).attrs.get('chunk_tail_policy') == 'pool_pad_train' for p in stores)


def zarr_passthrough_batch(batch: dict[str, object]) -> dict[str, object]:
    return batch


class ZarrChunkLocalBatchSampler(Sampler[list[int]]):
    """Yield batches that stay inside one patch-store chunk.

    The chunk order is randomized per epoch; optional DDP support partitions
    chunks across ranks so every batch remains chunk-local.
    """

    def __init__(
        self,
        records: Sequence[CutoutRecord],
        *,
        batch_size: int,
        shuffle: bool,
        seed: int,
        num_replicas: int = 1,
        rank: int = 0,
        drop_last: bool = False,
        shuffle_within_chunk: bool = True,
        equalize_replicas: bool = False,
    ) -> None:
        self.records = list(records)
        self.batch_size = max(1, int(batch_size))
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.num_replicas = max(1, int(num_replicas))
        self.rank = int(rank)
        self.drop_last = bool(drop_last)
        self.shuffle_within_chunk = bool(shuffle_within_chunk)
        self.equalize_replicas = bool(equalize_replicas)
        self.epoch = 0
        self._chunks = _build_zarr_record_chunks(self.records)
        self._preserve_parent_tails = self.drop_last and _new_parent_tail_policy(self.records)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _rank_chunks_for_rank(self, rank: int) -> list[list[int]]:
        chunks = [list(chunk) for chunk in self._chunks]
        rng = random.Random(self.seed + self.epoch)
        if self.shuffle:
            rng.shuffle(chunks)
        if self._preserve_parent_tails:
            if self.shuffle and self.shuffle_within_chunk:
                for chunk in chunks:
                    rng.shuffle(chunk)
            chunks = _pool_parent_chunk_tails(chunks, self.batch_size)
            return chunks[int(rank) :: self.num_replicas]
        chunks = chunks[int(rank) :: self.num_replicas]
        if self.shuffle and self.shuffle_within_chunk:
            for chunk in chunks:
                rng.shuffle(chunk)
        return chunks

    def _batch_count(self, chunks: Sequence[Sequence[int]]) -> int:
        total = 0
        for chunk in chunks:
            if self.drop_last:
                total += len(chunk) // self.batch_size
            else:
                total += (len(chunk) + self.batch_size - 1) // self.batch_size
        return total

    def _truncate_to_batches(self, chunks: Sequence[Sequence[int]], target_batches: int) -> list[list[int]]:
        out: list[list[int]] = []
        remaining = max(0, int(target_batches))
        for chunk in chunks:
            if remaining <= 0:
                break
            n_batches = self._batch_count([chunk])
            if n_batches <= remaining:
                out.append(list(chunk))
                remaining -= n_batches
                continue
            keep = remaining * self.batch_size
            if keep > 0:
                out.append(list(chunk[:keep]))
            break
        return out

    def _rank_chunks(self) -> list[list[int]]:
        chunks = self._rank_chunks_for_rank(self.rank)
        if self.equalize_replicas and self.num_replicas > 1:
            target_batches = (max if self._preserve_parent_tails else min)(
                self._batch_count(self._rank_chunks_for_rank(replica_rank))
                for replica_rank in range(self.num_replicas)
            )
            if self._preserve_parent_tails:
                missing = target_batches - self._batch_count(chunks)
                donor = next((list(c) for c in self._chunks if c), [])
                for _ in range(missing):
                    chunks.append([donor[i % len(donor)] for i in range(self.batch_size)])
            else:
                chunks = self._truncate_to_batches(chunks, target_batches)
        return chunks

    def __iter__(self) -> Iterator[list[int]]:
        for chunk in self._rank_chunks():
            for start in range(0, len(chunk), self.batch_size):
                batch = chunk[start : start + self.batch_size]
                if len(batch) < self.batch_size and self.drop_last:
                    continue
                yield batch

    def __len__(self) -> int:
        total = 0
        for chunk in self._rank_chunks():
            if self.drop_last:
                total += len(chunk) // self.batch_size
            else:
                total += (len(chunk) + self.batch_size - 1) // self.batch_size
        return total

    def max_local_chunk_size(self) -> int:
        chunks = self._rank_chunks()
        return max((len(chunk) for chunk in chunks), default=0)


class ZarrChunkBatchIterableDataset(IterableDataset):
    """Worker-owned Zarr chunk iterator that yields already-collated batches."""

    def __init__(
        self,
        records: Sequence[CutoutRecord],
        *,
        batch_size: int,
        shuffle: bool,
        seed: int,
        num_replicas: int = 1,
        rank: int = 0,
        drop_last: bool = False,
        shuffle_within_chunk: bool = True,
        equalize_replicas: bool = False,
        augment: bool = False,
        multiprocessing_context: str | None = None,
        **dataset_kwargs,
    ) -> None:
        super().__init__()
        self.records = list(records)
        self.batch_size = max(1, int(batch_size))
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.num_replicas = max(1, int(num_replicas))
        self.rank = int(rank)
        self.drop_last = bool(drop_last)
        self.shuffle_within_chunk = bool(shuffle_within_chunk)
        self.equalize_replicas = bool(equalize_replicas)
        self.deterministic_augment = False
        self.sample_dataset = ZarrCutoutDataset(self.records, augment=augment, **dataset_kwargs)
        self._chunks = _build_zarr_record_chunks(self.records)
        self._preserve_parent_tails = self.drop_last and _new_parent_tail_policy(self.records)
        # The epoch semaphore must come from the same context as DataLoader.
        # A fork-context SemLock cannot be passed to spawned worker processes.
        self._epoch = mp.get_context(multiprocessing_context).Value("i", 0)

    def set_epoch(self, epoch: int) -> None:
        with self._epoch.get_lock():
            self._epoch.value = int(epoch)

    def _epoch_value(self) -> int:
        with self._epoch.get_lock():
            return int(self._epoch.value)

    def _rank_chunks_for_rank(self, *, epoch: int, rank: int) -> list[list[int]]:
        chunks = [list(chunk) for chunk in self._chunks]
        rng = random.Random(self.seed + int(epoch))
        if self.shuffle:
            rng.shuffle(chunks)
        if self._preserve_parent_tails:
            if self.shuffle and self.shuffle_within_chunk:
                for chunk in chunks:
                    rng.shuffle(chunk)
            chunks = _pool_parent_chunk_tails(chunks, self.batch_size)
            return chunks[int(rank) :: self.num_replicas]
        chunks = chunks[int(rank) :: self.num_replicas]
        if self.shuffle and self.shuffle_within_chunk:
            for chunk in chunks:
                rng.shuffle(chunk)
        return chunks

    def _batch_count(self, chunks: Sequence[Sequence[int]]) -> int:
        total = 0
        for chunk in chunks:
            if self.drop_last:
                total += len(chunk) // self.batch_size
            else:
                total += (len(chunk) + self.batch_size - 1) // self.batch_size
        return total

    def _truncate_to_batches(self, chunks: Sequence[Sequence[int]], target_batches: int) -> list[list[int]]:
        out: list[list[int]] = []
        remaining = max(0, int(target_batches))
        for chunk in chunks:
            if remaining <= 0:
                break
            n_batches = self._batch_count([chunk])
            if n_batches <= remaining:
                out.append(list(chunk))
                remaining -= n_batches
                continue
            keep = remaining * self.batch_size
            if keep > 0:
                out.append(list(chunk[:keep]))
            break
        return out

    def _rank_chunks(self, *, epoch: int) -> list[list[int]]:
        chunks = self._rank_chunks_for_rank(epoch=epoch, rank=self.rank)
        if self.equalize_replicas and self.num_replicas > 1:
            target_batches = (max if self._preserve_parent_tails else min)(
                self._batch_count(self._rank_chunks_for_rank(epoch=epoch, rank=replica_rank))
                for replica_rank in range(self.num_replicas)
            )
            if self._preserve_parent_tails:
                missing = target_batches - self._batch_count(chunks)
                donor = next((list(c) for c in self._chunks if c), [])
                for _ in range(missing):
                    chunks.append([donor[i % len(donor)] for i in range(self.batch_size)])
            else:
                chunks = self._truncate_to_batches(chunks, target_batches)
        return chunks

    def _worker_chunks(self, *, epoch: int) -> list[list[int]]:
        chunks = self._rank_chunks(epoch=epoch)
        worker = get_worker_info()
        if worker is None:
            return chunks
        return chunks[int(worker.id) :: max(1, int(worker.num_workers))]

    def __iter__(self) -> Iterator[dict[str, object]]:
        for chunk in self._worker_chunks(epoch=self._epoch_value()):
            _clear_all_zarr_chunk_caches()
            for start in range(0, len(chunk), self.batch_size):
                indices = chunk[start : start + self.batch_size]
                if len(indices) < self.batch_size and self.drop_last:
                    continue
                samples = []
                previous_store = None
                for idx in indices:
                    store, _ = _parse_zarr_uri(self.records[int(idx)].image_paths[0])
                    if self._preserve_parent_tails and previous_store is not None and store != previous_store:
                        # Pooled tails can touch many parents: do not retain a
                        # full decoded chunk for each parent in the worker.
                        _clear_all_zarr_chunk_caches()
                    if self.deterministic_augment:
                        # Reproducible flips across epoch-boundary restarts, independent of persistent worker RNG.
                        previous_rng = random.getstate()
                        try:
                            random.seed(self.seed + 1000003*self._epoch_value() + int(idx))
                            samples.append(self.sample_dataset[int(idx)])
                        finally:
                            random.setstate(previous_rng)
                    else:
                        samples.append(self.sample_dataset[int(idx)])
                    previous_store = store
                yield collate_cutouts(samples)

    def __len__(self) -> int:
        total = 0
        for chunk in self._rank_chunks(epoch=self._epoch_value()):
            if self.drop_last:
                total += len(chunk) // self.batch_size
            else:
                total += (len(chunk) + self.batch_size - 1) // self.batch_size
        return total

    def incomplete_batch_count(self) -> int:
        if self.drop_last:
            return 0
        return sum(1 for chunk in self._rank_chunks(epoch=self._epoch_value()) if len(chunk) % self.batch_size)

    def local_sample_count(self) -> int:
        return sum(len(chunk) for chunk in self._rank_chunks(epoch=self._epoch_value()))

    def max_local_chunk_size(self) -> int:
        chunks = self._rank_chunks(epoch=self._epoch_value())
        return max((len(chunk) for chunk in chunks), default=0)


def discover_zarr_records(
    root: Path,
    *,
    bands: Sequence[str],
    max_records: int | None = None,
    include_grid_gap_tiles: bool = True,
) -> list[CutoutRecord]:
    root = Path(root).expanduser().resolve()
    stores = iter_zarr_stores(root)
    records: list[CutoutRecord] = []
    wanted_bands = tuple(str(band) for band in bands)
    for store in stores:
        manifest_path = store.parent / f"{store.name}_manifest.json"
        try:
            reader = PatchZarrReader(store)
        except (FileNotFoundError, json.JSONDecodeError) as exc:
            if not is_cold_zarr(store) and not manifest_path.exists():
                print(f"[zarr] skip incomplete store without manifest: {store} ({exc})", flush=True)
                continue
            raise
        attrs = reader.attrs
        if attrs.get("cellect_overlay") and not manifest_path.exists():
            print(f"[zarr] skip unpublished overlay: {store}", flush=True)
            continue
        if attrs.get("format") == "cellect_direct_patch_zarr" and not is_cold_zarr(store) and not manifest_path.exists():
            print(f"[zarr] skip incomplete direct store without manifest: {store}", flush=True)
            continue
        if bool(attrs.get("image_level_training", False)):
            continue
        store_bands = tuple(str(b) for b in attrs.get("bands", []))
        if wanted_bands and store_bands and tuple(wanted_bands) != store_bands:
            continue
        n = int(reader.meta("images").shape[0])
        tile_x0 = reader.read_full_small("tile_x0").astype(np.int32, copy=False)
        tile_y0 = reader.read_full_small("tile_y0").astype(np.int32, copy=False)
        tile_names = _decode_fixed_utf8(reader.read_full_small("tile_name"))
        dataset_sources = _decode_fixed_utf8(reader.read_full_small("dataset_source"))
        tract = str(attrs.get("tract", ""))
        patch = str(attrs.get("patch", zarr_store_stem(store)))
        try:
            rel_root = str(store.parent.relative_to(root))
        except ValueError:
            rel_root = ""
        for i in range(n):
            dataset_source = dataset_sources[i] if i < len(dataset_sources) else str(attrs.get("dataset_source", "zarr"))
            tile_name = tile_names[i] if i < len(tile_names) else f"sample_{i:06d}"
            if not include_grid_gap_tiles and is_gap_tile(tile_name):
                continue
            variant = attrs.get("cellect_overlay", {}).get("variant_id", "")
            sample_name = f"{variant}/{tile_name}" if variant else tile_name
            name = f"{tract}/{dataset_source}/{patch}/{sample_name}" if tract else f"{dataset_source}/{patch}/{sample_name}"
            records.append(
                CutoutRecord(
                    name=name,
                    image_paths=(_zarr_uri(store, i),),
                    meas_path="",
                    x0=int(tile_x0[i]),
                    y0=int(tile_y0[i]),
                    tile_name=tile_name,
                    tract=tract,
                    patch=patch,
                    relative_root=rel_root,
                    dataset_source=dataset_source or "zarr",
                )
            )
            if max_records is not None and len(records) >= int(max_records):
                return records
    if not records:
        raise RuntimeError(f"No Zarr records found under {root}")
    return records


def zarr_image_input_roots(root: Path, *, hsc_root=None, space_root=None) -> dict[str, Path]:
    """Explicit family roots replace --root for discovery, not for image scaling.

    Accept either a collection directory or its zarr/ child. With no override,
    preserve legacy --root behavior and discover all families there.
    """
    supplied={name:value for name,value in [('hsc',hsc_root),('space',space_root)] if value}
    if not supplied:return {'all':Path(root).expanduser().resolve()}
    result={}
    for name,value in supplied.items():
        path=Path(value).expanduser().resolve()
        if (path/'zarr').is_dir():path=path/'zarr'
        if not (path.is_dir() or (is_cold_zarr(path) and path.is_file())):
            raise FileNotFoundError(f'{name} Zarr root does not exist: {path}')
        result[name]=path
    return result


def _image_store_family(attrs: dict) -> str:
    tract=str(attrs.get('tract',''));dataset=str(attrs.get('dataset','')).lower()
    if tract=='Abell2744' or tract.startswith('COSMOS_') or dataset in ('abell','cosmos'):return 'space'
    bands=attrs.get('bands',[])
    if dataset.startswith('hsc') or (bands and all(str(b).startswith(('HSC-','NB')) for b in bands)):return 'hsc'
    return 'other'


def _image_store_readers(root: Path, *, hsc_root=None, space_root=None):
    inputs=zarr_image_input_roots(root,hsc_root=hsc_root,space_root=space_root)
    grouped={}
    for family,path in inputs.items():grouped.setdefault(path,set()).add(family)
    seen=set()
    for base,families in grouped.items():
        for store in iter_zarr_stores(base):
            resolved=store.resolve()
            if resolved in seen:continue
            manifest=store.parent/f'{store.name}_manifest.json'
            try:reader=PatchZarrReader(store)
            except (FileNotFoundError,json.JSONDecodeError) as exc:
                if not is_cold_zarr(store) and not manifest.exists():
                    print(f'[zarr] skip incomplete store without manifest: {store} ({exc})',flush=True);continue
                raise
            attrs=reader.attrs
            if attrs.get('cellect_overlay') and not manifest.exists():
                print(f'[zarr] skip unpublished overlay: {store}',flush=True);continue
            if attrs.get('format')=='cellect_direct_patch_zarr' and not is_cold_zarr(store) and not manifest.exists():
                print(f'[zarr] skip incomplete direct store without manifest: {store}',flush=True);continue
            if not attrs.get('image_level_training',False) or len(attrs.get('bands',[]))!=1:continue
            if 'all' not in families and _image_store_family(attrs) not in families:continue
            seen.add(resolved)
            yield store,reader,base


def discover_zarr_image_bands(root: Path, *, hsc_root=None, space_root=None) -> list[str]:
    return sorted({str(reader.attrs['bands'][0]) for _,reader,_ in
        _image_store_readers(root,hsc_root=hsc_root,space_root=space_root)})


def log_zarr_scaling(root: Path, *, hsc_root=None, space_root=None, bands=(), image_level=True):
    """Report actual persisted inputs, never relabel old arrays as new scaling.

    Metadata only: no science image chunks are opened and no scaling is rerun.
    Different definitions are listed separately, including mixed-root training.
    """
    wanted = set(map(str, bands)) - {'all'}
    print('[scaling] Training input=stored_zarr_passthrough; runtime_rescaling=false; reading scaling metadata', flush=True)
    if image_level:
        stores = ((p, r.attrs) for p, r, _ in _image_store_readers(
            root, hsc_root=hsc_root, space_root=space_root))
    else:
        root = Path(root).expanduser().resolve()
        stores = ((p, read_zarr_store_attrs(p)) for p in iter_zarr_stores(root)
                  if is_cold_zarr(p) or (p/'.zattrs').is_file())
    definitions = {}
    for path, attrs in stores:
        if wanted and not wanted.intersection(map(str, attrs.get('bands', []))):
            continue
        mode = attrs.get('image_scaling_mode', attrs.get('scaling_mode', 'unknown'))
        contract = attrs.get('image_scaling_contract')
        if not contract:
            composite = str(mode).replace('_', '-') in (
                'zscore-log-lupton-rgb', 'zscore-lupton-log-rgb', 'log-lupton-rgb')
            contract = dict(version=attrs.get('image_scaling_version',
                'legacy_raw_first_unversioned' if composite else 'unversioned_unknown'),
                mode=mode, order=attrs.get('image_scaling_order',
                'prepared_intensity -> log/lupton -> channel_standardize -> clip' if composite else 'unknown'),
                statistics_scope=attrs.get('image_scaling_scope', 'unknown'),
                lupton_q=attrs.get('image_lupton_q'), lupton_stretch=attrs.get('image_lupton_stretch'),
                log_a=attrs.get('image_log_a'), clip_threshold=attrs.get('image_clip_threshold',attrs.get('clip_threshold')))
        key = json.dumps(contract, sort_keys=True)
        if key not in definitions:
            definitions[key] = dict(contract=contract, stores=0, example_store=str(path))
        definitions[key]['stores'] += 1
    summary = dict(input='stored_zarr_passthrough', runtime_rescaling=False,
                   definitions=list(definitions.values()))
    for definition in summary['definitions']:
        print('[scaling] '+json.dumps(definition, sort_keys=True), flush=True)
    if not definitions:
        print('[scaling] No matching scaling metadata found; definition=unknown', flush=True)
    return summary


def discover_zarr_image_records(
    root: Path,
    *,
    bands: Sequence[str],
    max_records: int | None = None,
    hsc_root: Path | str | None = None,
    space_root: Path | str | None = None,
    include_grid_gap_tiles: bool = True,
) -> list[CutoutRecord]:
    """Discover single-band image-level Zarr samples for SAM detector training."""

    root = Path(root).expanduser().resolve()
    records: list[CutoutRecord] = []
    names: set[str] = set()
    wanted_bands = {str(band) for band in bands}
    for store,reader,input_root in _image_store_readers(root,hsc_root=hsc_root,space_root=space_root):
        attrs = reader.attrs
        store_bands = tuple(str(b) for b in attrs.get("bands", []))
        band = store_bands[0]
        if wanted_bands and band not in wanted_bands:
            continue
        n = int(reader.meta("images").shape[0])
        tile_x0 = reader.read_full_small("tile_x0").astype(np.int32, copy=False)
        tile_y0 = reader.read_full_small("tile_y0").astype(np.int32, copy=False)
        tile_names = _decode_fixed_utf8(reader.read_full_small("tile_name"))
        groups = _decode_fixed_utf8(reader.read_full_small("group")) if reader.has_array("group") else []
        dataset_sources = (
            _decode_fixed_utf8(reader.read_full_small("dataset_source")) if reader.has_array("dataset_source") else []
        )
        tract = str(attrs.get("tract", ""))
        patch = str(attrs.get("patch", zarr_store_stem(store).split("__", 1)[0]))
        store_group = _infer_group_from_store_name(store)
        try:
            rel_root = str(store.parent.relative_to(input_root))
        except ValueError:
            rel_root = ""
        for i in range(n):
            dataset_source = dataset_sources[i] if i < len(dataset_sources) else str(attrs.get("dataset_source", "zarr"))
            group = groups[i] if i < len(groups) and groups[i] else store_group
            tile_name = tile_names[i] if i < len(tile_names) else f"sample_{i:06d}"
            if not include_grid_gap_tiles and is_gap_tile(tile_name):
                continue
            variant = attrs.get("cellect_overlay", {}).get("variant_id", "")
            parts = [value for value in (tract, dataset_source, patch, group, band, variant, tile_name) if value]
            record_name='/'.join(parts)
            if record_name in names:
                raise ValueError(f'Duplicate image record from Zarr inputs: {record_name}; select one version of each dataset')
            names.add(record_name)
            records.append(
                CutoutRecord(
                    name=record_name,
                    image_paths=(_zarr_uri(store, i),),
                    meas_path="",
                    x0=int(tile_x0[i]),
                    y0=int(tile_y0[i]),
                    tile_name=tile_name,
                    tract=tract,
                    patch=patch,
                    relative_root=rel_root,
                    dataset_source=dataset_source or "zarr",
                )
            )
            if max_records is not None and len(records) >= int(max_records):
                return records
    if not records:
        raise RuntimeError(f"No image-level Zarr records found under {root}")
    return records


def _target_defaults_from_pu(
    *,
    confidence: Tensor,
    shape: Tensor,
    shape_weight: Tensor,
    conf_weight: Tensor,
    pu: Tensor,
) -> dict[str, Tensor]:
    clean = pu == 1
    center = pu == 2
    ignore = pu == 3
    background = pu == 4
    strict_center = pu == 5
    bright = pu == 6
    source_union = clean | center | ignore
    return {
        "seg": clean.to(dtype=torch.long),
        "confidence": confidence.to(dtype=torch.long),
        "shape": shape.to(dtype=torch.float32),
        "shape_weight": shape_weight.to(dtype=torch.float32),
        "confidence_weight": conf_weight.to(dtype=torch.float32),
        "seg_loss_weight": torch.where(
            clean | background | strict_center | bright,
            conf_weight.to(dtype=torch.float32),
            torch.zeros_like(conf_weight, dtype=torch.float32),
        ),
        "clean_mask": clean.to(dtype=torch.uint8),
        "center_only_mask": center.to(dtype=torch.uint8),
        "ignore_mask": ignore.to(dtype=torch.uint8),
        "strict_center_only_mask": strict_center.to(dtype=torch.uint8),
        "strict_ignore_mask": torch.zeros_like(pu, dtype=torch.uint8),
        "source_union_mask": source_union.to(dtype=torch.uint8),
        "background_mask": background.to(dtype=torch.uint8),
        "bright_mask": bright.to(dtype=torch.uint8),
        "pu_class_mask": pu.to(dtype=torch.uint8),
        "pseudo_mask": torch.zeros_like(pu, dtype=torch.uint8),
    }


class ZarrCutoutDataset(Dataset):
    def __init__(self, records: Sequence[CutoutRecord], *, augment: bool = False, **_unused) -> None:
        self.records = list(records)
        self.augment = bool(augment)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, object]:
        rec = self.records[idx]
        store, sample_idx = _parse_zarr_uri(rec.image_paths[0])
        reader = _reader(str(store))
        image = torch.from_numpy(reader.read_first_axis("images", sample_idx).astype(np.float32, copy=False))
        band_conf = torch.from_numpy(reader.read_first_axis("band_confidence", sample_idx).astype(np.int64, copy=False))
        band_conf_weight = torch.from_numpy(reader.read_first_axis("band_conf_weight", sample_idx).astype(np.float32, copy=False))
        band_shape = torch.from_numpy(reader.read_first_axis("band_shape", sample_idx).astype(np.float32, copy=False))
        band_shape_weight = torch.from_numpy(reader.read_first_axis("band_shape_weight", sample_idx).astype(np.float32, copy=False))
        band_pu = torch.from_numpy(reader.read_first_axis("band_pu_class_mask", sample_idx).astype(np.uint8, copy=False))
        mask_instances, valid_mask, trusted_background = read_instance_targets(
            reader, sample_idx, band_pu, image)

        band_targets = [
            _target_defaults_from_pu(
                confidence=band_conf[b],
                shape=band_shape[b],
                shape_weight=band_shape_weight[b],
                conf_weight=band_conf_weight[b],
                pu=band_pu[b],
            )
            for b in range(int(image.shape[0]))
        ]
        offsets = reader.read_full_small("source_offsets").astype(np.int64, copy=False)
        centers_flat = reader.read_full_small("source_centers").astype(np.float32, copy=False)
        ids_flat = reader.read_full_small("source_ids").astype(np.int64, copy=False)
        band_centers = []
        band_ids = []
        for b in range(int(image.shape[0])):
            s0, s1 = int(offsets[sample_idx, b]), int(offsets[sample_idx, b + 1])
            band_centers.append(torch.from_numpy(centers_flat[s0:s1]))
            band_ids.append(torch.from_numpy(ids_flat[s0:s1]))
        centers = band_centers[0] if band_centers else torch.empty((0, 2), dtype=torch.float32)
        ids = band_ids[0] if band_ids else torch.empty((0,), dtype=torch.long)
        empty_centers = [torch.empty((0, 2), dtype=torch.float32) for _ in band_targets]
        empty_ids = [torch.empty((0,), dtype=torch.long) for _ in band_targets]
        band_strict_center_only_centers = list(empty_centers)
        band_strict_center_only_ids = list(empty_ids)
        if reader.has_array("strict_center_only_offsets"):
            strict_offsets = reader.read_full_small("strict_center_only_offsets").astype(np.int64, copy=False)
            strict_centers_flat = reader.read_full_small("strict_center_only_centers").astype(np.float32, copy=False)
            strict_ids_flat = (
                reader.read_full_small("strict_center_only_ids").astype(np.int64, copy=False)
                if reader.has_array("strict_center_only_ids")
                else np.full((len(strict_centers_flat),), -1, dtype=np.int64)
            )
            band_strict_center_only_centers = []
            band_strict_center_only_ids = []
            for b in range(int(image.shape[0])):
                s0, s1 = int(strict_offsets[sample_idx, b]), int(strict_offsets[sample_idx, b + 1])
                band_strict_center_only_centers.append(torch.from_numpy(strict_centers_flat[s0:s1]))
                band_strict_center_only_ids.append(torch.from_numpy(strict_ids_flat[s0:s1]))

        band_shape_source_centers = []
        band_shape_source_values = []
        band_shape_source_classes = []
        band_shape_source_ids = []
        band_shape_source_weights = []
        band_shape_source_moment_eligible = []
        if reader.has_array("shape_source_offsets"):
            shape_offsets = reader.read_full_small("shape_source_offsets").astype(np.int64, copy=False)
            shape_centers_flat = reader.read_full_small("shape_source_centers").astype(np.float32, copy=False)
            shape_values_flat = reader.read_full_small("shape_source_values").astype(np.float32, copy=False)
            shape_classes_flat = reader.read_full_small("shape_source_classes").astype(np.uint8, copy=False)
            shape_ids_flat = reader.read_full_small("shape_source_ids").astype(np.int64, copy=False)
            shape_weights_flat, moment_flat = reader.shape_source_aux
            for b in range(int(image.shape[0])):
                s0, s1 = int(shape_offsets[sample_idx, b]), int(shape_offsets[sample_idx, b + 1])
                band_shape_source_centers.append(torch.from_numpy(shape_centers_flat[s0:s1]))
                band_shape_source_values.append(torch.from_numpy(shape_values_flat[s0:s1]))
                band_shape_source_classes.append(torch.from_numpy(shape_classes_flat[s0:s1]))
                band_shape_source_ids.append(torch.from_numpy(shape_ids_flat[s0:s1]))
                band_shape_source_weights.append(torch.from_numpy(shape_weights_flat[s0:s1]))
                band_shape_source_moment_eligible.append(None if moment_flat is None else torch.from_numpy(moment_flat[s0:s1].astype(bool)))
        else:
            # Backward compatibility for stores created before source-level
            # shape metadata was added. Only clean centers are recoverable.
            h, w = int(image.shape[-2]), int(image.shape[-1])
            for b, source_centers in enumerate(band_centers):
                rounded = source_centers.round().to(dtype=torch.long)
                valid = (
                    torch.isfinite(source_centers).all(dim=1)
                    & (source_centers[:, 0] >= 0.0)
                    & (source_centers[:, 0] < float(w))
                    & (source_centers[:, 1] >= 0.0)
                    & (source_centers[:, 1] < float(h))
                )
                source_centers = source_centers[valid]
                rounded = rounded[valid]
                if rounded.numel():
                    rounded[:, 0].clamp_(0, w - 1)
                    rounded[:, 1].clamp_(0, h - 1)
                source_ids = band_ids[b][valid]
                values = (
                    band_shape[b, :, rounded[:, 1], rounded[:, 0]].transpose(0, 1).contiguous()
                    if rounded.numel()
                    else torch.empty((0, 3), dtype=torch.float32)
                )
                band_shape_source_centers.append(source_centers)
                band_shape_source_values.append(values)
                band_shape_source_classes.append(torch.ones((len(source_centers),), dtype=torch.uint8))
                band_shape_source_ids.append(source_ids)
                band_shape_source_weights.append(torch.ones(len(source_ids), dtype=torch.float32))
                band_shape_source_moment_eligible.append(None)

        if self.augment and random.random() < 0.5:
            width = int(image.shape[-1])
            image = torch.flip(image, dims=(-1,))
            mask_instances = flip_instance_targets(mask_instances, width)
            valid_mask = torch.flip(valid_mask, dims=(-1,))
            trusted_background = torch.flip(trusted_background, dims=(-1,))
            flipped_targets = []
            for target in band_targets:
                target = {key: value.clone() for key, value in target.items()}
                for key, value in list(target.items()):
                    if value.ndim >= 2:
                        target[key] = torch.flip(value, dims=(-1,))
                target["shape"][2] = -target["shape"][2]
                flipped_targets.append(target)
            band_targets = flipped_targets
            band_centers = [c.clone() for c in band_centers]
            for c in band_centers:
                if c.numel():
                    c[:, 0] = float(width - 1) - c[:, 0]
            band_strict_center_only_centers=[c.clone() for c in band_strict_center_only_centers]
            for c in band_strict_center_only_centers:
                if c.numel():c[:,0]=float(width-1)-c[:,0]
            centers = band_centers[0] if band_centers else centers
            band_shape_source_centers = [c.clone() for c in band_shape_source_centers]
            band_shape_source_values = [v.clone() for v in band_shape_source_values]
            for source_centers, source_values in zip(band_shape_source_centers, band_shape_source_values):
                if source_centers.numel():
                    source_centers[:, 0] = float(width - 1) - source_centers[:, 0]
                    source_values[:, 2] = -source_values[:, 2]

        # Compact overlays append synthetic rows after the original rows of each tile.
        # Native catalogue IDs can be arbitrarily large, so use the base-store offsets.
        injection = None
        overlay = reader.attrs.get("cellect_overlay")
        if overlay and reader.attrs.get("compact_injection") and not self.augment:
            base = _reader(str(overlay["source"]))
            native_counts = np.diff(base.read_full_small("source_offsets")[sample_idx])
            native_strict = (np.diff(base.read_full_small("strict_center_only_offsets")[sample_idx])
                             if base.has_array("strict_center_only_offsets") else np.zeros_like(native_counts))
            ignored = np.empty((0, 2), np.float32)
            if reader.has_array("injection_ignore_offsets"):
                start, end = reader.read_full_small("injection_ignore_offsets")[sample_idx:sample_idx+2]
                ignored = reader.read_full_small("injection_ignore_xy")[start:end]
            injection = []
            for b, (n, ns) in enumerate(zip(native_counts, native_strict, strict=True)):
                injection.append(dict(catalog_count=int(n),
                    centers=torch.cat((band_centers[b][n:], band_strict_center_only_centers[b][ns:])),
                    ids=torch.cat((band_ids[b][n:], band_strict_center_only_ids[b][ns:])),
                    ignored=torch.from_numpy(ignored.copy())))
        primary = band_targets[0]
        shape_source_centers = band_shape_source_centers[0]
        shape_source_values = band_shape_source_values[0]
        shape_source_classes = band_shape_source_classes[0]
        shape_source_ids = band_shape_source_ids[0]
        return {
            "image": image,
            "detection_injection": injection,
            "proposal_metadata": {key:reader.attrs.get(key) for key in
                ('confidence_config','image_fits','reference_fits','patch','dataset',
                 'mask_moment_policy','mask_moment_weak_snr_threshold')},
            "band_names": list(reader.attrs.get("bands", [])),
            "pixel_scale_arcsec": reader.attrs.get("confidence_config", {}).get("pixel_scale_arcsec"),
            "band_mask_instances": mask_instances,
            "band_valid_mask": valid_mask,
            "band_trusted_background": trusted_background,
            "seg": primary["seg"],
            "confidence": primary["confidence"],
            "shape": primary["shape"],
            "shape_weight": primary["shape_weight"],
            "confidence_weight": primary["confidence_weight"],
            "seg_loss_weight": primary["seg_loss_weight"],
            "clean_mask": primary["clean_mask"],
            "center_only_mask": primary["center_only_mask"],
            "ignore_mask": primary["ignore_mask"],
            "strict_center_only_mask": primary["strict_center_only_mask"],
            "strict_ignore_mask": primary["strict_ignore_mask"],
            "source_union_mask": primary["source_union_mask"],
            "background_mask": primary["background_mask"],
            "bright_mask": primary["bright_mask"],
            "pu_class_mask": primary["pu_class_mask"],
            "pseudo_mask": primary["pseudo_mask"],
            "band_seg": torch.stack([target["seg"] for target in band_targets]),
            "band_confidence": torch.stack([target["confidence"] for target in band_targets]),
            "band_shape": torch.stack([target["shape"] for target in band_targets]),
            "band_shape_weight": torch.stack([target["shape_weight"] for target in band_targets]),
            "band_confidence_weight": torch.stack([target["confidence_weight"] for target in band_targets]),
            "band_seg_loss_weight": torch.stack([target["seg_loss_weight"] for target in band_targets]),
            "band_clean_mask": torch.stack([target["clean_mask"] for target in band_targets]),
            "band_center_only_mask": torch.stack([target["center_only_mask"] for target in band_targets]),
            "band_ignore_mask": torch.stack([target["ignore_mask"] for target in band_targets]),
            "band_strict_center_only_mask": torch.stack([target["strict_center_only_mask"] for target in band_targets]),
            "band_strict_ignore_mask": torch.stack([target["strict_ignore_mask"] for target in band_targets]),
            "band_source_union_mask": torch.stack([target["source_union_mask"] for target in band_targets]),
            "band_background_mask": torch.stack([target["background_mask"] for target in band_targets]),
            "band_bright_mask": torch.stack([target["bright_mask"] for target in band_targets]),
            "band_pu_class_mask": torch.stack([target["pu_class_mask"] for target in band_targets]),
            "band_pseudo_mask": torch.stack([target["pseudo_mask"] for target in band_targets]),
            "centers": centers,
            "ids": ids,
            "ignore_centers": torch.empty((0, 2), dtype=torch.float32),
            "strict_center_only_centers": band_strict_center_only_centers[0] if band_strict_center_only_centers else torch.empty((0, 2), dtype=torch.float32),
            "strict_ignore_centers": torch.empty((0, 2), dtype=torch.float32),
            "band_centers": band_centers,
            "band_ids": band_ids,
            "band_ignore_centers": list(empty_centers),
            "band_strict_center_only_centers": band_strict_center_only_centers,
            "band_strict_ignore_centers": list(empty_centers),
            "band_strict_center_only_ids": band_strict_center_only_ids,
            "band_rejected_ids": list(empty_ids),
            "shape_source_centers": shape_source_centers,
            "shape_source_values": shape_source_values,
            "shape_source_classes": shape_source_classes,
            "shape_source_ids": shape_source_ids,
            "shape_source_weights": band_shape_source_weights[0],
            "band_shape_source_centers": band_shape_source_centers,
            "band_shape_source_values": band_shape_source_values,
            "band_shape_source_classes": band_shape_source_classes,
            "band_shape_source_ids": band_shape_source_ids,
            "band_shape_source_weights": band_shape_source_weights,
            "band_shape_source_moment_eligible": band_shape_source_moment_eligible,
            "name": rec.name,
            "tile_name": rec.tile_name,
            "tract": rec.tract,
            "patch": rec.patch,
            "relative_root": rec.relative_root,
            "dataset_source": rec.dataset_source,
            "x0": rec.x0,
            "y0": rec.y0,
            "image_paths": rec.image_paths,
        }
