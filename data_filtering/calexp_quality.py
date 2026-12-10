"""Compatibility exports; use :mod:`preprocessing.utils.calexp_quality` in active code."""

from preprocessing.utils import calexp_quality as _impl

__all__ = getattr(_impl, "__all__", [name for name in vars(_impl) if not name.startswith("_")])
globals().update({name: value for name, value in vars(_impl).items() if not name.startswith("__")})
