import ctypes
import functools
import os
from ctypes import (CFUNCTYPE, POINTER, byref, c_double, c_int, c_size_t,
                    c_uint, c_void_p)

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_LIB_PATH = os.environ.get(
    "CROSS_DECOMPOSITION_LIB",
    os.path.join(_HERE, "libcross_decomposition.so"),
)
if not os.path.exists(_LIB_PATH):
    raise OSError(f"Не найдена {_LIB_PATH}")

_lib = ctypes.CDLL(_LIB_PATH)
_libc = ctypes.CDLL(None) 
_libc.srand.argtypes = [c_uint]
_libc.srand.restype = None

_OUT = [POINTER(POINTER(c_double)), POINTER(POINTER(c_double)), POINTER(c_size_t)]
_TAIL = [c_double, c_size_t, c_size_t, c_void_p, c_int, c_int]

_lib.cross_decomposition.argtypes = [POINTER(c_double), c_size_t, c_size_t] + _OUT + _TAIL
_lib.cross_decomposition.restype = None

_F_TYPE = CFUNCTYPE(c_double, c_size_t, c_size_t)
_lib.fcross_decomposition.argtypes = [_F_TYPE, c_size_t, c_size_t] + _OUT + _TAIL
_lib.fcross_decomposition.restype = None

_lib.cd_free.argtypes = [POINTER(c_double), POINTER(c_double)]
_lib.cd_free.restype = None


def _seed(seed):
    if seed is not None:
        _libc.srand(c_uint(seed & 0xFFFFFFFF))


def _check_params(rank_prediction, max_rank):
    if rank_prediction < 0 or max_rank < 0:
        raise ValueError("rank_prediction/max_rank должны быть >= 0")


def _empty(n, m):
    return (np.empty((n, 0), dtype=np.float64),
            np.empty((m, 0), dtype=np.float64), 0)


def _collect(U_ptr, V_ptr, r_out, n, m):
    r = int(r_out.value)
    try:
        if r > 0:
            if not U_ptr or not V_ptr:
                raise MemoryError("r > 0, но U/V = NULL")
            U = np.ctypeslib.as_array(U_ptr, shape=(n, r)).copy()
            V = np.ctypeslib.as_array(V_ptr, shape=(m, r)).copy()
        else:
            U, V, _ = _empty(n, m)
    finally:
        if U_ptr or V_ptr:
            _lib.cd_free(U_ptr, V_ptr)
    return U, V, r


def cross_decomposition(
    A,
    epsilon: float = 1e-12,
    rank_prediction: int = 0,
    max_rank: int = 0,
    search_depth: int = 0,
    search_tries: int = 2,
    seed=None,
):
    A = np.ascontiguousarray(A, dtype=np.float64)
    if A.ndim != 2:
        raise ValueError("A must be a 2D array")
    n, m = A.shape
    if n == 0 or m == 0:
        return _empty(n, m)
    _check_params(rank_prediction, max_rank)
    _seed(seed)

    U_ptr = POINTER(c_double)()
    V_ptr = POINTER(c_double)()
    r_out = c_size_t(0)

    _lib.cross_decomposition(
        A.ctypes.data_as(POINTER(c_double)),
        c_size_t(n), c_size_t(m),
        byref(U_ptr), byref(V_ptr), byref(r_out),
        c_double(epsilon),
        c_size_t(rank_prediction), c_size_t(max_rank),
        None,
        c_int(search_depth), c_int(search_tries),
    )
    return _collect(U_ptr, V_ptr, r_out, n, m)


def fcross_decomposition(
    F,
    n: int, m: int,
    epsilon: float = 1e-12,
    rank_prediction: int = 0,
    max_rank: int = 0,
    search_depth: int = 0,
    search_tries: int = 2,
    seed=None,
    cache_size: int = 0,
):
  
    n, m = int(n), int(m)
    if n <= 0 or m <= 0:
        return _empty(n, m)
    _check_params(rank_prediction, max_rank)
    _seed(seed)

    target = functools.lru_cache(maxsize=cache_size)(F) if cache_size > 0 else F
    err = []

    def wrapped(i, j):
        try:
            return float(target(i, j))
        except Exception as e: 
            err.append(e)
            return float("nan") 

    cb = _F_TYPE(wrapped)  

    U_ptr = POINTER(c_double)()
    V_ptr = POINTER(c_double)()
    r_out = c_size_t(0)

    _lib.fcross_decomposition(
        cb,
        c_size_t(n), c_size_t(m),
        byref(U_ptr), byref(V_ptr), byref(r_out),
        c_double(epsilon),
        c_size_t(rank_prediction), c_size_t(max_rank),
        None,
        c_int(search_depth), c_int(search_tries),
    )

    U, V, r = _collect(U_ptr, V_ptr, r_out, n, m) 
    if err:
        raise err[0]
    return U, V, r
