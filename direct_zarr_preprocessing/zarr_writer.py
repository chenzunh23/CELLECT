"""Compatibility exports; use :mod:`preprocessing.utils.zarr_writer` in active code."""

from preprocessing.utils import zarr_writer as _impl

__all__ = getattr(_impl, "__all__", [name for name in vars(_impl) if not name.startswith("_")])
globals().update({name: value for name, value in vars(_impl).items() if not name.startswith("__")})
