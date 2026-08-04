"""Centralised random number generation for ASNU.

Network generation is stochastic, so results must be reproducible from a seed.
This module owns a single ``random.Random`` instance and a single
``numpy.random.Generator`` that every other module draws from.

Using private instances (rather than ``random.seed`` / ``np.random.seed``)
means seeding ASNU never disturbs the caller's own global random state --
important when ASNU is used inside a larger simulation.

Usage
-----
>>> from asnu.core.rng import set_seed, py_rng, np_rng
>>> set_seed(42)
>>> py_rng().random()
"""

import random as _random

import numpy as _np

_PY_RNG = _random.Random()
_NP_RNG = _np.random.default_rng()
_SEED = None


def set_seed(seed):
    """Reseed both ASNU generators.

    Parameters
    ----------
    seed : int or None
        Seed value. ``None`` reseeds non-deterministically from OS entropy,
        which is the default behaviour when no seed is requested.
    """
    global _PY_RNG, _NP_RNG, _SEED
    _SEED = seed
    _PY_RNG = _random.Random(seed)
    _NP_RNG = _np.random.default_rng(seed)


def get_seed():
    """Return the seed most recently passed to :func:`set_seed` (or None)."""
    return _SEED


def py_rng():
    """Return the shared ``random.Random`` instance."""
    return _PY_RNG


def np_rng():
    """Return the shared ``numpy.random.Generator`` instance."""
    return _NP_RNG


def derive_seed(offset):
    """Derive a stable child seed from the current seed.

    Lets sub-components (e.g. the numba refinement kernel, which needs a plain
    integer) stay reproducible and yet decorrelated from each other. Returns a
    non-negative 32-bit integer. Falls back to a random draw when unseeded.
    """
    if _SEED is None:
        return int(_NP_RNG.integers(0, 2 ** 31 - 1))
    return int((int(_SEED) + int(offset) * 2654435761) % (2 ** 31 - 1))
