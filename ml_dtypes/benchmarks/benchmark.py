# Copyright 2026 The ml_dtypes Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Benchmarks for ml_dtypes casts, scalar fills, padding, and copies."""

import google_benchmark
import ml_dtypes
import numpy as np

_SIZES = (1 << 14, 1 << 24)
_MASK_SIZE = 1 << 18

_FILL_DTYPES = (
    ("bf16", ml_dtypes.bfloat16),
    ("e4m3fn", ml_dtypes.float8_e4m3fn),
    ("int4", ml_dtypes.int4),
    ("complex32", ml_dtypes.complex32),
    ("u8", np.uint8),
    ("u16", np.uint16),
    ("f16", np.float16),
    ("u32", np.uint32),
)

_MASK_DTYPES = (
    ("bf16", ml_dtypes.bfloat16),
    ("e4m3fn", ml_dtypes.float8_e4m3fn),
    ("complex32", ml_dtypes.complex32),
    ("u8", np.uint8),
    ("f16", np.float16),
    ("u32", np.uint32),
)

_MASK_CAST_PAIRS = (
    ("bf16_to_f32", ml_dtypes.bfloat16, np.float32),
    ("f32_to_bf16", np.float32, ml_dtypes.bfloat16),
    ("f32_to_e4m3fn", np.float32, ml_dtypes.float8_e4m3fn),
    ("int32_to_int4", np.int32, ml_dtypes.int4),
)

_CAST_PAIRS = (
    ("bf16_to_f32", ml_dtypes.bfloat16, np.float32),
    ("f32_to_bf16", np.float32, ml_dtypes.bfloat16),
    ("e4m3fn_to_f16", ml_dtypes.float8_e4m3fn, np.float16),
    ("e4m3fn_to_f32", ml_dtypes.float8_e4m3fn, np.float32),
    ("f32_to_e4m3fn", np.float32, ml_dtypes.float8_e4m3fn),
    ("e5m2_to_f32", ml_dtypes.float8_e5m2, np.float32),
    ("f32_to_e5m2", np.float32, ml_dtypes.float8_e5m2),
    ("e8m0fnu_to_f32", ml_dtypes.float8_e8m0fnu, np.float32),
    ("f32_to_e8m0fnu", np.float32, ml_dtypes.float8_e8m0fnu),
    ("f4_e2m1fn_to_f16", ml_dtypes.float4_e2m1fn, np.float16),
    ("f4_e2m1fn_to_f32", ml_dtypes.float4_e2m1fn, np.float32),
    ("f32_to_f4_e2m1fn", np.float32, ml_dtypes.float4_e2m1fn),
    ("bf16_to_e4m3fn", ml_dtypes.bfloat16, ml_dtypes.float8_e4m3fn),
    ("e4m3fn_to_bf16", ml_dtypes.float8_e4m3fn, ml_dtypes.bfloat16),
    ("int4_to_int32", ml_dtypes.int4, np.int32),
    ("int32_to_int4", np.int32, ml_dtypes.int4),
)


def _make_cast_benchmark(src_dtype, dst_dtype, *, strided: bool):
  def _bench(state):
    n = state.range(0)
    if strided:
      src = np.ones(2 * n, dtype=src_dtype)[::2]
    else:
      src = np.ones(n, dtype=src_dtype)
    dst = np.empty(n, dtype=dst_dtype)
    # Warm up lazy LUT initialization and caches before timing.
    np.copyto(dst, src)
    while state:
      np.copyto(dst, src)
    state.items_processed = state.iterations * n
    state.bytes_processed = (
        state.iterations * n * (src.dtype.itemsize + dst.dtype.itemsize)
    )

  return _bench


def _make_fill_benchmark(dtype, value):
  def _bench(state):
    n = state.range(0)
    dst = np.empty(n, dtype=dtype)
    scalar = dtype(value)
    dst[:] = scalar
    while state:
      dst[:] = scalar
    state.items_processed = state.iterations * n
    state.bytes_processed = state.iterations * n * dst.dtype.itemsize

  return _bench


def _make_pad_zero_benchmark(dtype):
  def _bench(state):
    n = state.range(0)
    half = n // 2
    pad_width = n - half
    src = np.ones(half, dtype=dtype)
    np.pad(src, (0, pad_width), mode="constant", constant_values=0)
    while state:
      np.pad(src, (0, pad_width), mode="constant", constant_values=0)
    state.items_processed = state.iterations * n
    state.bytes_processed = state.iterations * (half + n) * src.dtype.itemsize

  return _bench


def _make_random_mask(n: int) -> np.ndarray:
  return np.random.default_rng(0).random(n) < 0.5


def _make_mask_read_benchmark(dtype):
  def _bench(state):
    n = state.range(0)
    src = np.ones(n, dtype=dtype)
    mask = _make_random_mask(n)
    selected = int(mask.sum())
    _ = src[mask]
    while state:
      _ = src[mask]
    state.items_processed = state.iterations * selected
    state.bytes_processed = state.iterations * selected * 2 * src.dtype.itemsize

  return _bench


def _make_mask_fill_benchmark(dtype, value):
  def _bench(state):
    n = state.range(0)
    dst = np.empty(n, dtype=dtype)
    mask = _make_random_mask(n)
    selected = int(mask.sum())
    scalar = dtype(value)
    dst[mask] = scalar
    while state:
      dst[mask] = scalar
    state.items_processed = state.iterations * selected
    state.bytes_processed = state.iterations * selected * dst.dtype.itemsize

  return _bench


def _make_where_benchmark(dtype):
  def _bench(state):
    n = state.range(0)
    a = np.ones(n, dtype=dtype)
    b = np.zeros(n, dtype=dtype)
    mask = _make_random_mask(n)
    np.where(mask, a, b)
    while state:
      np.where(mask, a, b)
    state.items_processed = state.iterations * n
    state.bytes_processed = state.iterations * n * 2 * a.dtype.itemsize

  return _bench


def _make_copy_strided_benchmark(dtype):
  def _bench(state):
    n = state.range(0)
    src = np.ones(2 * n, dtype=dtype)[::2]
    dst = np.empty(n, dtype=dtype)
    np.copyto(dst, src)
    while state:
      np.copyto(dst, src)
    state.items_processed = state.iterations * n
    state.bytes_processed = state.iterations * n * 2 * src.dtype.itemsize

  return _bench


def _make_cast_mask_benchmark(src_dtype, dst_dtype):
  def _bench(state):
    n = state.range(0)
    src = np.ones(n, dtype=src_dtype)
    dst = np.empty(n, dtype=dst_dtype)
    mask = _make_random_mask(n)
    selected = int(mask.sum())
    np.copyto(dst, src, where=mask)
    while state:
      np.copyto(dst, src, where=mask)
    state.items_processed = state.iterations * selected
    state.bytes_processed = (
        state.iterations * selected * (src.dtype.itemsize + dst.dtype.itemsize)
    )

  return _bench


def _register(fn, name: str, sizes=_SIZES):
  fn = google_benchmark.option.unit(google_benchmark.kMillisecond)(fn)
  fn = google_benchmark.option.arg_names(["n"])(fn)
  for size in sizes:
    fn = google_benchmark.option.arg(size)(fn)
  google_benchmark.register(fn, name=name)


def _register_benchmarks():
  for name, src_dtype, dst_dtype in _CAST_PAIRS:
    for strided, suffix in ((False, ""), (True, "_strided")):
      _register(
          _make_cast_benchmark(src_dtype, dst_dtype, strided=strided),
          f"cast_{name}{suffix}",
      )
  for name, dtype in _FILL_DTYPES:
    _register(_make_fill_benchmark(dtype, 0), f"fill_zero_{name}")
    _register(_make_fill_benchmark(dtype, 1), f"fill_nonzero_{name}")
    _register(_make_pad_zero_benchmark(dtype), f"pad_zero_{name}")
    _register(_make_cast_benchmark(dtype, dtype, strided=False), f"copy_{name}")
  for name, dtype in _MASK_DTYPES:
    _register(
        _make_mask_read_benchmark(dtype), f"mask_read_{name}", (_MASK_SIZE,)
    )
    _register(
        _make_mask_fill_benchmark(dtype, 0),
        f"mask_fill_zero_{name}",
        (_MASK_SIZE,),
    )
    _register(
        _make_mask_fill_benchmark(dtype, 1),
        f"mask_fill_nonzero_{name}",
        (_MASK_SIZE,),
    )
    _register(_make_where_benchmark(dtype), f"where_{name}", (_MASK_SIZE,))
    _register(
        _make_copy_strided_benchmark(dtype),
        f"copy_strided_{name}",
        (_MASK_SIZE,),
    )
  for name, src_dtype, dst_dtype in _MASK_CAST_PAIRS:
    _register(
        _make_cast_mask_benchmark(src_dtype, dst_dtype),
        f"cast_mask_{name}",
        (_MASK_SIZE,),
    )


_register_benchmarks()


if __name__ == "__main__":
  google_benchmark.main()
