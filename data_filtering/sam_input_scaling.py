"""Compatibility exports; use :mod:`preprocessing.utils.sam_input_scaling` in active code."""

from preprocessing.utils import sam_input_scaling as _impl

__all__ = getattr(_impl, "__all__", [name for name in vars(_impl) if not name.startswith("_")])
globals().update({name: value for name, value in vars(_impl).items() if not name.startswith("__")})
