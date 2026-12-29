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

"""Test cases for custom complex types."""

import numbers
import operator
import pickle
import sys

import ml_dtypes
import numpy as np
from numpy import ma
import pytest


ComplexWarning = np.exceptions.ComplexWarning


COMPLEX_SCTYPES = [ml_dtypes.complex32, ml_dtypes.bcomplex32]

# Test values that should round trip
COMPLEX_VALUES = [
    0j,
    1 + 0j,
    0 + 1j,
    1 + 1j,
    -1 - 1j,
    0.5 + 0.5j,
    2.0 - 3.0j,
    complex("nan"),
    complex("inf"),
    complex("-inf"),
    complex(1, np.inf),
    complex(0, -np.nan),
    complex(1, np.nan),
]


def assert_expected_dtype(result, expected, sctype):
  if expected.dtype in [np.complex64, np.complex128]:
    assert result.dtype == sctype
  elif expected.dtype == np.bool_:
    assert result.dtype == np.bool_
  elif sctype == ml_dtypes.complex32:
    assert result.dtype == np.float16
  elif sctype == ml_dtypes.bcomplex32:
    assert result.dtype == ml_dtypes.bfloat16
  else:
    raise AssertionError("Unexpected sctype")


# =================================
# Scalar and basic Python API tests
# =================================


@pytest.mark.parametrize("sctype", COMPLEX_SCTYPES)
def test_module_name(sctype):
  assert sctype.__module__ == "ml_dtypes"


@pytest.mark.parametrize("sctype", COMPLEX_SCTYPES)
def test_dtype_from_string(sctype):
  """Test creating dtype from string name."""
  assert np.dtype(sctype.__name__) == np.dtype(sctype)


@pytest.mark.parametrize("sctype", COMPLEX_SCTYPES)
@pytest.mark.parametrize("byteorder", ["=", "S"])
@pytest.mark.parametrize(
    "start, stop, step",
    [
        (0, 0, 1),
        (0, 1, 1),
        (0, 2, 1),
        (0, 5, 1),
        (1, 4, 0.5),
        (4, 0, -1),
    ],
)
def test_arange(sctype, byteorder, start, stop, step):
  dtype = np.dtype(sctype).newbyteorder(byteorder)
  result = np.arange(start, stop, step, dtype=dtype)
  expected = np.arange(start, stop, step, dtype=np.complex64)
  assert result.dtype == dtype
  np.testing.assert_array_equal(result.astype(np.complex64), expected)


@pytest.mark.parametrize("sctype", COMPLEX_SCTYPES)
@pytest.mark.parametrize("start, stop", [(1, 4), (1 + 2j, 4 + 8j), (4j, 1j)])
@pytest.mark.parametrize("num", [0, 1, 2, 4])
@pytest.mark.parametrize("dtype", [None, np.complex64])
def test_linspace(sctype, start, stop, num, dtype):
  result = np.linspace(sctype(start), sctype(stop), num, dtype=dtype)
  expected = np.linspace(start, stop, num, dtype=np.complex64)
  assert result.dtype == np.dtype(sctype if dtype is None else dtype)
  np.testing.assert_array_equal(result.astype(np.complex64), expected)


@pytest.mark.parametrize("sctype", COMPLEX_SCTYPES)
def test_pickleable(sctype):
  # Create complex array from real and imaginary parts
  x = np.asarray(COMPLEX_VALUES, dtype=sctype)
  x_out = pickle.loads(pickle.dumps(x))
  assert x_out.dtype == x.dtype
  np.testing.assert_array_equal(x_out.astype("complex"), x.astype("complex"))


@pytest.mark.parametrize("sctype", COMPLEX_SCTYPES)
@pytest.mark.parametrize("value", COMPLEX_VALUES)
def test_round_trip_to_complex(sctype, value):
  res = complex(sctype(value))
  np.testing.assert_equal(value, res)


@pytest.mark.parametrize("sctype", COMPLEX_SCTYPES)
def test_constructor(sctype):
  # Test that the constructor accepts the typical things (two arguments, string)
  z = sctype(1, 3)
  assert z == 1 + 3j
  z = sctype("1+3j")
  assert z == 1 + 3j


@pytest.mark.parametrize("sctype", COMPLEX_SCTYPES)
def test_constructor_python_int_beyond_int64(sctype):
  with np.errstate(all="ignore"):
    for value in (2**63, -(2**63) - 1, 2**64, 2**100):
      np.testing.assert_equal(
          complex(sctype(value)), complex(sctype(float(value)))
      )
  with pytest.raises(OverflowError):
    sctype(2**1024)


@pytest.mark.parametrize("sctype", COMPLEX_SCTYPES)
def test_float_and_int_conversion(sctype):
  z = sctype(1.5)
  with pytest.warns(ComplexWarning):
    assert float(z) == 1.5
  with pytest.warns(ComplexWarning):
    assert int(z) == 1


@pytest.mark.parametrize("sctype", COMPLEX_SCTYPES)
def test_int_large_inf_nan(sctype):
  z = sctype(1e20)
  if np.isinf(float(z.real)):
    with pytest.warns(ComplexWarning), pytest.raises(OverflowError):
      int(z)
  else:
    with pytest.warns(ComplexWarning):
      assert int(z) == int(float(z.real))

  with pytest.warns(ComplexWarning), pytest.raises(OverflowError):
    int(sctype(complex("inf")))
  with pytest.warns(ComplexWarning), pytest.raises(OverflowError):
    int(sctype(complex("-inf")))
  with pytest.warns(ComplexWarning), pytest.raises(ValueError):
    int(sctype(complex("nan")))


@pytest.mark.parametrize("sctype", COMPLEX_SCTYPES)
def test_real_imag_scalars(sctype):
  # real and image works on the scalar
  z = sctype(3 + 4j)
  assert z.real == 3.0
  assert z.imag == 4.0


@pytest.mark.parametrize("sctype", COMPLEX_SCTYPES)
def test_real_imag_arrays(sctype):
  # Test ml_dtypes.real() and ml_dtypes.imag() helpers.
  arr = np.array([1 + 2j, 3 + 4j], dtype=sctype)
  real_part = ml_dtypes.real(arr)
  imag_part = ml_dtypes.imag(arr)
  expected_dtype = ml_dtypes.finfo(sctype).dtype  # the real one
  assert real_part.dtype == imag_part.dtype == expected_dtype
  np.testing.assert_array_equal(real_part, [1.0, 3.0])
  np.testing.assert_array_equal(imag_part, [2.0, 4.0])


@pytest.mark.parametrize("sctype", COMPLEX_SCTYPES)
@pytest.mark.skipif(
    np.lib.NumpyVersion(np.__version__) < "2.5.0",
    reason="NumPy 2.5 introduced real and imag ufuncs.",
)
def test_real_imag_arrays_numpy25(sctype):
  source = np.array([[1 + 2j, 3 + 4j], [5 + 6j, 7 + 8j]], dtype=np.complex64)
  expected_dtype = ml_dtypes.finfo(sctype).dtype  # the real one

  for arr, expected in (
      (source.astype(sctype), source),
      (source.astype(sctype).T, source.T),
      (source.astype(sctype)[::-1, ::-1], source[::-1, ::-1]),
  ):
    for attr, func, expected_part in (
        ("real", np.real, expected.real),
        ("imag", np.imag, expected.imag),
    ):
      attr_result = getattr(arr, attr)
      func_result = func(arr)
      assert attr_result.dtype == func_result.dtype == expected_dtype
      np.testing.assert_array_equal(attr_result, expected_part)
      np.testing.assert_array_equal(func_result, expected_part)
      assert np.shares_memory(arr, attr_result)
      assert np.shares_memory(arr, func_result)


@pytest.mark.parametrize("sctype", COMPLEX_SCTYPES)
@pytest.mark.skipif(
    np.lib.NumpyVersion(np.__version__) < "2.5.0",
    reason="NumPy 2.5 introduced real and imag ufuncs.",
)
def test_real_imag_arrays_numpy25_write_through(sctype):
  arr = np.array([1 + 2j, 3 + 4j], dtype=sctype)
  arr.real[...] = [5, 7]
  arr.imag[...] = [6, 8]
  np.testing.assert_array_equal(
      arr.astype(np.complex64), np.array([5 + 6j, 7 + 8j])
  )


@pytest.mark.parametrize("sctype", COMPLEX_SCTYPES)
def test_complex_byteswap_round_trip(sctype):
  expected = np.array([1 + 2j, 3 + 4j], dtype=np.complex64)
  arr = expected.astype(sctype)
  swapped = arr.byteswap().view(arr.dtype.newbyteorder())
  np.testing.assert_array_equal(swapped.astype(np.complex64), expected)


@pytest.fixture
def complex_sort_values():
  return np.array(
      [
          complex(0, np.nan),
          1 + 0j,
          complex(np.nan, 1),
          complex(np.nan, 0),
          0 + 1j,
          complex(np.nan, np.nan),
          complex(-2, np.nan),
          complex(3, np.nan),
          complex(np.nan, -2),
          -1 - 1j,
          complex(-np.inf, 2),
          complex(np.inf, -2),
          1 + 0j,
      ],
      dtype=np.complex64,
  )


@pytest.mark.parametrize("sctype", COMPLEX_SCTYPES)
@pytest.mark.parametrize("kind", ["quicksort", "heapsort", "stable"])
@pytest.mark.parametrize("strided", [False, True])
def test_sort_nan_order(sctype, kind, strided, complex_sort_values):
  x = np.stack([complex_sort_values, complex_sort_values[::-1]]).astype(sctype)
  if strided:
    x = x[:, ::-1]
  expected = np.sort(x.astype(np.complex64), kind=kind)

  result = np.sort(x, kind=kind)

  assert result.dtype == sctype
  # Compare components separately: a complex NaN must not hide its other part.
  np.testing.assert_array_equal(result.astype(np.complex64).real, expected.real)
  np.testing.assert_array_equal(result.astype(np.complex64).imag, expected.imag)


@pytest.mark.parametrize("sctype", COMPLEX_SCTYPES)
@pytest.mark.parametrize("strided", [False, True])
def test_argsort_nan_order(sctype, strided, complex_sort_values):
  x = complex_sort_values.astype(sctype)
  if strided:
    x = x[::-1]

  np.testing.assert_array_equal(
      np.argsort(x, kind="stable"),
      np.argsort(x.astype(np.complex64), kind="stable"),
  )


@pytest.mark.parametrize("sctype", COMPLEX_SCTYPES)
@pytest.mark.parametrize("func", [np.argmax, np.argmin])
@pytest.mark.parametrize("strided", [False, True])
def test_argmax_argmin(sctype, func, strided, complex_sort_values):
  finite = [2 - 1j, -1 + 1j, 2 + 3j, -1 - 2j, 2 + 3j, -1 - 2j, 0j]
  arrays = [
      np.array(finite, dtype=np.complex64),
      # The first value must win even if it is less extreme than zero.
      np.array([-1 - 1j, -2 + 0j], dtype=np.complex64),
      np.array([1 + 1j, 2 + 0j], dtype=np.complex64),
      np.array([complex(-np.inf, -np.inf)], dtype=np.complex64),
      np.array([complex(np.inf, np.inf)], dtype=np.complex64),
      complex_sort_values[~np.isnan(complex_sort_values)],
  ]
  # Start at each value in turn, so that each NaN is the first one once.
  arrays += [complex_sort_values[i:] for i in range(len(complex_sort_values))]
  for expected in arrays:
    x = expected.astype(sctype)
    if strided:
      x, expected = x[::-1], expected[::-1]
    assert func(x) == func(expected)


@pytest.mark.parametrize("sctype", COMPLEX_SCTYPES)
@pytest.mark.parametrize("func", [np.argmax, np.argmin])
@pytest.mark.parametrize("axis", [0, 1])
def test_argmax_argmin_axis_and_byteswap(sctype, func, axis):
  expected = np.array(
      [[1 + 2j, 3 - 1j, 3 + 1j], [-1 + 0j, 3 + 1j, -1 - 5j]], dtype=np.complex64
  )
  x = expected.astype(sctype)
  swapped = x.byteswap().view(x.dtype.newbyteorder())
  np.testing.assert_array_equal(func(x, axis=axis), func(expected, axis=axis))
  np.testing.assert_array_equal(
      func(swapped, axis=axis), func(expected, axis=axis)
  )


@pytest.mark.parametrize("sctype", COMPLEX_SCTYPES)
@pytest.mark.parametrize("side", ["left", "right"])
def test_searchsorted_nan_order(sctype, side, complex_sort_values):
  ordered = np.sort(complex_sort_values)

  np.testing.assert_array_equal(
      np.searchsorted(
          ordered.astype(sctype), complex_sort_values.astype(sctype), side=side
      ),
      np.searchsorted(ordered, complex_sort_values, side=side),
  )


@pytest.mark.parametrize("sctype", COMPLEX_SCTYPES)
@pytest.mark.skipif(
    np.lib.NumpyVersion(np.__version__) < "2.5.0",
    reason="NumPy 2.5 introduced real and imag ufuncs.",
)
def test_real_imag_byteswapped_arrays_numpy25(sctype):
  source = np.array([1 + 2j, 3 + 4j], dtype=np.complex64)
  arr = source.astype(sctype)
  swapped = arr.byteswap().view(arr.dtype.newbyteorder())
  np.testing.assert_array_equal(swapped.real, source.real)
  np.testing.assert_array_equal(swapped.imag, source.imag)


@pytest.mark.parametrize("sctype", COMPLEX_SCTYPES)
@pytest.mark.parametrize("value", COMPLEX_VALUES)
def test_str_repr(sctype, value):
  z = sctype(value)
  assert str(z) == str(value)
  assert repr(z) == str(value)


@pytest.mark.parametrize("sctype", COMPLEX_SCTYPES)
@pytest.mark.parametrize("value", COMPLEX_VALUES)
def test_format(sctype, value):
  z = sctype(value)
  c = complex(z)
  assert f"{z}" == f"{c}"
  assert f"{z:.2f}" == f"{c:.2f}"
  assert f"{z:.4e}" == f"{c:.4e}"
  assert f"{z:.8}" == f"{c:.8}"
  assert format(z, ".3g") == format(c, ".3g")
  assert format(z) == format(c)


@pytest.mark.parametrize("sctype", COMPLEX_SCTYPES)
@pytest.mark.parametrize("value", COMPLEX_VALUES)
def test_hash(sctype, value):
  # Test that we hash the same as NumPy (except for NaN)
  if not np.isnan(value):
    assert hash(sctype(value)) == hash(value)
  else:
    assert hash(sctype(value)) != hash(value)


@pytest.mark.parametrize("sctype", COMPLEX_SCTYPES)
def test_negate(sctype):
  """Test unary negation."""
  values = [3 + 4j, -1.5 - 2.5j, 0 + 1j, 1 + 0j]
  for val in values:
    result = -sctype(val)
    expected = sctype(-np.complex64(val))
    np.testing.assert_allclose(
        complex(result), complex(expected), rtol=1e-2, atol=1e-2
    )


@pytest.mark.parametrize("sctype", COMPLEX_SCTYPES)
@pytest.mark.parametrize(
    "op,a,b",
    [
        (operator.add, 1.5 + 2.5j, 3.25 + 4.75j),
        (operator.add, -2.5 + 1.5j, 1.25 - 3.75j),
        (operator.sub, 5.5 + 6.5j, 2.25 + 3.25j),
        (operator.sub, 1 + 1j, 2 + 2j),
        (operator.mul, 2.5 + 1.5j, 1.25 + 2.75j),
        (operator.mul, 3 + 4j, 1 - 1j),
        (operator.truediv, 6 + 8j, 2 + 0j),
        (operator.truediv, 10 + 5j, 2 + 1j),
    ],
)
def test_binary_operators(sctype, op, a, b):
  """Test binary operators: result should match complex64 computation."""
  result = op(sctype(a), sctype(b))
  expected = sctype(op(np.complex64(a), np.complex64(b)))
  assert type(result) is sctype  # pylint: disable=unidiomatic-typecheck

  np.testing.assert_allclose(
      complex(result), complex(expected), rtol=1e-2, atol=1e-2
  )


@pytest.mark.parametrize("sctype", COMPLEX_SCTYPES)
@pytest.mark.parametrize(
    "op",
    [
        operator.eq,
        operator.ne,
        operator.lt,
        operator.le,
        operator.gt,
        operator.ge,
    ],
)
@pytest.mark.parametrize("other", COMPLEX_VALUES)
def test_comparisons(sctype, op, other):
  """Test equality comparisons."""
  val = sctype(1 + 2j)
  other = sctype(other)
  result = op(val, other)
  # NOTE(seberg): This compares with arrays, NumPy is actually doing a different
  # thing for scalars. (Does not honor imaginary NaN necessarily.)
  with np.errstate(invalid="ignore"):
    expected = op(np.complex64([val]), np.complex64([other]))[0]
  assert result == expected


@pytest.mark.parametrize("sctype", COMPLEX_SCTYPES)
def test_casts_from_wide_floats_round_once(sctype):
  # Values just below and above the midpoint between 1 and the next larger
  # value of the component type. Rounding them to float32 first would produce
  # the midpoint itself.
  eps = float(ml_dtypes.finfo(sctype).eps)
  midpoint = 1 + eps / 2
  below, above = midpoint - 2**-40, midpoint + 2**-40
  expected = complex(1, 1 + eps)
  assert complex(sctype(complex(below, above))) == expected
  assert complex(sctype(below, above)) == expected
  assert complex(sctype(above)) == 1 + eps
  for dtype in [np.complex128, np.clongdouble]:
    x = np.array([complex(below, above)], dtype=dtype)
    assert complex(x.astype(sctype)[0]) == expected
    assert complex(sctype(x[0])) == expected
  for dtype in [np.float64, np.longdouble]:
    x = np.array([below, above], dtype=dtype)
    np.testing.assert_array_equal(
        x.astype(sctype).astype(np.complex128), [1, 1 + eps]
    )
    assert complex(sctype(x[1])) == 1 + eps
    assert complex(sctype(x[0], x[1])) == expected

  if np.finfo(np.longdouble).nmant > 52:
    # Offsets below float64 precision collapse onto `midpoint` if narrowed
    # through double before rounding to `sctype`.
    delta_ld = np.longdouble(2) ** -60
    below_ld = np.longdouble(midpoint) - delta_ld
    above_ld = np.longdouble(midpoint) + delta_ld
    assert np.float64(below_ld) == midpoint
    assert np.float64(above_ld) == midpoint
    x_ld = np.array([below_ld, above_ld], dtype=np.longdouble)
    np.testing.assert_array_equal(
        x_ld.astype(sctype).astype(np.complex128), [1, 1 + eps]
    )
    assert complex(sctype(below_ld)) == 1
    assert complex(sctype(above_ld)) == 1 + eps
    assert complex(sctype(below_ld, above_ld)) == expected
    assert complex(sctype(above_ld, 0)) == 1 + eps
    assert complex(sctype(0, above_ld)) == complex(0, 1 + eps)
    z_ld = np.empty(1, dtype=np.clongdouble)
    z_ld.real[0] = below_ld
    z_ld.imag[0] = above_ld
    assert complex(z_ld.astype(sctype)[0]) == expected
    assert complex(sctype(z_ld[0])) == expected


def test_bcomplex32_casts_from_wide_integers_round_once():
  # 2**30 + 2**22 + 1 rounds to 2**30 + 2**22 as a float32, which is halfway
  # between two bfloat16 values.
  value = 2**30 + 2**22 + 1
  expected = 2**30 + 2**23
  assert complex(ml_dtypes.bcomplex32(value)) == expected
  assert complex(ml_dtypes.bcomplex32(-value)) == -expected
  assert complex(ml_dtypes.bcomplex32(value, -value)) == complex(
      expected, -expected
  )
  assert complex(ml_dtypes.bcomplex32(np.int64(value))) == expected
  assert complex(ml_dtypes.bcomplex32(np.int64(-value))) == -expected
  for dtype in [np.int32, np.uint32, np.int64, np.uint64]:
    x = np.array([value], dtype=dtype)
    assert complex(x.astype(ml_dtypes.bcomplex32)[0]) == expected
    assert complex(ml_dtypes.bcomplex32(x[0])) == expected
    assert complex(ml_dtypes.bcomplex32(x[0], 0)) == expected
    assert complex(ml_dtypes.bcomplex32(0, x[0])) == complex(0, expected)
  for dtype in [np.int32, np.int64]:
    x = np.array([-value], dtype=dtype)
    assert complex(x.astype(ml_dtypes.bcomplex32)[0]) == -expected
    assert complex(ml_dtypes.bcomplex32(x[0])) == -expected
    assert complex(ml_dtypes.bcomplex32(x[0], 0)) == -expected

  # (1 << 53) + (1 << 45) + 1 rounds to 2**53 + 2**45 as a float64 (an even
  # bfloat16 tie), so narrowing through double rounds down instead of up.
  wide_val = (1 << 53) + (1 << 45) + 1
  wide_expected = float((1 << 53) + (1 << 46))
  assert float(wide_val) == float((1 << 53) + (1 << 45))
  assert complex(ml_dtypes.bcomplex32(wide_val)) == wide_expected
  assert complex(ml_dtypes.bcomplex32(wide_val, 0)) == wide_expected
  assert complex(ml_dtypes.bcomplex32(0, wide_val)) == complex(0, wide_expected)
  assert complex(ml_dtypes.bcomplex32(wide_val, -wide_val)) == complex(
      wide_expected, -wide_expected
  )
  for scalar in [np.int64(wide_val), np.uint64(wide_val)]:
    assert complex(ml_dtypes.bcomplex32(scalar)) == wide_expected
    assert complex(ml_dtypes.bcomplex32(scalar, 0)) == wide_expected
    assert complex(ml_dtypes.bcomplex32(0, scalar)) == complex(0, wide_expected)


@pytest.mark.parametrize("sctype", COMPLEX_SCTYPES)
def test_construct_from_invalid_value_raises(sctype):
  for bad in ("not a number", np.str_("not a number")):
    with pytest.raises(ValueError):
      sctype(bad)
  with pytest.raises(TypeError):
    sctype(b"not a number")
  for args in (
      ("1", 2),
      (1, "2"),
      (np.str_("1"), 2),
      (1, np.str_("2")),
      (1 + 2j, 3 + 4j),
      (1 + 2j, 3),
      (1, 3 + 4j),
      (sctype(1 + 2j), 3),
      (1, sctype(3 + 4j)),
      (np.complex64(1 + 2j), 3),
      (1, np.complex64(3 + 4j)),
  ):
    with pytest.raises(TypeError):
      sctype(*args)
  with pytest.raises((TypeError, ValueError)):
    sctype(np.datetime64("2020-01-01"))
  with pytest.raises((TypeError, ValueError)):
    sctype(np.datetime64("2020-01-01"), 0)
  with pytest.raises((TypeError, ValueError)):
    np.array([np.str_("not a number")], dtype=sctype)
  assert complex(sctype("0.5+1j")) == 0.5 + 1j
  assert complex(sctype(np.str_("0.5+1j"))) == 0.5 + 1j


# ==========================
# UFunc/array function tests
# ==========================


@pytest.mark.parametrize("sctype", COMPLEX_SCTYPES)
@pytest.mark.parametrize(
    "func",
    [
        np.fabs,
        np.cbrt,
        np.floor,
        np.ceil,
        np.trunc,
        np.deg2rad,
        np.rad2deg,
        np.spacing,
        np.signbit,
        np.modf,
        np.frexp,
    ],
)
def test_unimplemented_ufuncs(sctype, func):
  x = np.array([1 + 2j, 3 + 4j], dtype=sctype)
  with pytest.raises(TypeError):
    func(x)


@pytest.mark.parametrize("sctype", COMPLEX_SCTYPES)
@pytest.mark.parametrize(
    "func",
    [
        np.remainder,
        np.fmod,
        np.floor_divide,
        np.arctan2,
        np.hypot,
        np.logaddexp,
        np.logaddexp2,
        np.copysign,
        np.ldexp,
        np.nextafter,
    ],
)
def test_unimplemented_binary_ufuncs(sctype, func):
  x = np.array([1 + 2j, 3 + 4j], dtype=sctype)
  with pytest.raises(TypeError):
    func(x, x)


@pytest.mark.parametrize("sctype", COMPLEX_SCTYPES)
@pytest.mark.parametrize(
    "ufunc",
    [
        # Basic operations
        np.negative,
        np.positive,
        np.conjugate,
        # Absolute value (returns real)
        np.absolute,
        # Exponential and logarithmic
        np.exp,
        np.exp2,
        np.expm1,
        np.log,
        np.log2,
        np.log10,
        np.log1p,
        # Power and roots
        np.sqrt,
        np.square,
        np.reciprocal,
        # Rounding
        np.rint,
        np.sign,
        # Trigonometric
        np.sin,
        np.cos,
        np.tan,
        np.arcsin,
        np.arccos,
        np.arctan,
        # Hyperbolic
        np.sinh,
        np.cosh,
        np.tanh,
        np.arcsinh,
        np.arccosh,
        np.arctanh,
        # Logical and predicate functions
        np.logical_not,
        np.isfinite,
        np.isinf,
        np.isnan,
    ],
)
@np.errstate(all="ignore")
def test_unary_ufuncs(sctype, ufunc):
  """Test all unary ufuncs, we expect them to just use the float32 version."""
  rng = np.random.RandomState(seed=42)
  x = np.array(COMPLEX_VALUES)
  x = np.concatenate([x, rng.random(20).astype(np.float32).view(np.complex64)])
  x = x.astype(sctype)

  result = ufunc(x)
  expected = ufunc(x.astype(np.complex64))

  assert_expected_dtype(result, expected, sctype)
  if ufunc in [np.arctan, np.arctanh, np.cos, np.sinh, np.cosh]:
    # Arctan/arctanh seems to differe a bit with Inf/Nan results
    assert (np.isnan(expected) == np.isnan(result)).all()
    assert (np.isinf(expected) == np.isinf(result)).all()
    finite = np.isfinite(expected)
    expected = expected[finite]
    result = result[finite]
    x = x[finite]

  # Most ufuncs should match exactly. We compare in NumPy dtype
  # (but cast expected to lower precision once)
  dtype = expected.dtype
  expected = expected.astype(result.dtype).astype(dtype)

  if sys.platform == "win32":
    mismatch = np.zeros(len(x), dtype=bool)
    if ufunc == np.cos:
      # cos(1+infj) returns inf+infj instead of inf-infj
      mismatch = (ml_dtypes.real(x) == 1.0) & (ml_dtypes.imag(x) == np.inf)
    elif ufunc == np.sinh:
      # sinh(+/-inf+0j) returns +/-inf+infj instead of +/-inf+0j
      mismatch = np.isinf(ml_dtypes.real(x)) & (ml_dtypes.imag(x) == 0.0)
    elif ufunc == np.cosh:
      # cosh(-inf+0j) signs 0j wrong
      mismatch = (ml_dtypes.real(x) == -np.inf) & (ml_dtypes.imag(x) == 0.0)
    expected = expected[~mismatch]
    result = result[~mismatch]

  if np.issubdtype(dtype, np.inexact):
    rtol = 1e-2 if sctype == ml_dtypes.bcomplex32 else 1e-3
    atol = 1e-2 if sctype == ml_dtypes.bcomplex32 else 1e-3
    np.testing.assert_allclose(
        result.astype(dtype), expected, rtol=rtol, atol=atol, equal_nan=True
    )
  else:
    np.testing.assert_array_equal(result.astype(dtype), expected)


@pytest.mark.parametrize("sctype", COMPLEX_SCTYPES)
@pytest.mark.parametrize(
    "ufunc",
    [
        np.multiply,
        np.add,
        np.subtract,
        np.multiply,
        np.divide,
        np.true_divide,
        np.power,
        np.float_power,
        # Maximum and minimum
        np.maximum,
        np.minimum,
        np.fmax,
        np.fmin,
        # comparisons and logical ufuncs:
        np.equal,
        np.not_equal,
        np.less,
        np.greater,
        np.less_equal,
        np.greater_equal,
        np.logical_and,
        np.logical_or,
        np.logical_xor,
    ],
)
@np.errstate(all="ignore")
def test_binary_ufuncs(sctype, ufunc):
  """Test binary ufuncs."""
  rng = np.random.RandomState(seed=42)
  x = np.array(COMPLEX_VALUES)
  x = np.concatenate([x, rng.random(20).astype(np.float32).view(np.complex64)])
  x = x.astype(sctype)

  if ufunc in [np.power, np.float_power]:
    # TODO(seberg): std::power deals poorly with some values, drop for now.
    x = x[(ml_dtypes.real(x) != 0) & np.isfinite(x)]

  y = x[:, np.newaxis]

  result = ufunc(x, y)
  expected = ufunc(x.astype(np.complex64), y.astype(np.complex64))

  assert_expected_dtype(result, expected, sctype)
  if ufunc in [
      np.multiply,
      np.divide,
      np.true_divide,
      np.power,
      np.float_power,
  ]:
    np.testing.assert_allclose(
        result.astype(np.complex64),
        expected,
        rtol=float(ml_dtypes.finfo(sctype).eps),
    )
  else:
    # Most ufuncs should match exactly. We compare in NumPy dtype
    # (but cast expected to lower precision once)
    dtype = expected.dtype
    expected = expected.astype(result.dtype).astype(dtype)
    np.testing.assert_array_equal(result.astype(dtype), expected)


@pytest.mark.parametrize("sctype", COMPLEX_SCTYPES)
def test_dot_product(sctype):
  """Test dot product."""
  x = np.array([1 + 1j, 2 + 2j], dtype=sctype)
  y = np.array([1 - 1j, 2 - 2j], dtype=sctype)
  result = np.dot(x, y)
  expected = np.dot(x.astype(np.complex64), y.astype(np.complex64))
  np.testing.assert_allclose(complex(result), complex(expected), rtol=1e-2)


_INCOMPATIBLE_VALUES = [
    None,
    "string",
    "",
    {},
    {"a": 1},
    object(),
]


@pytest.mark.parametrize("sctype", COMPLEX_SCTYPES)
@pytest.mark.parametrize("other", _INCOMPATIBLE_VALUES)
@pytest.mark.parametrize("op", [operator.eq, operator.ne])
def test_comparison_equality_with_incompatible_types(sctype, other, op):
  val = sctype(1 + 1j)
  equiv_val = np.complex64(1 + 1j)
  assert op(val, other) == op(equiv_val, other)
  assert op(other, val) == op(other, equiv_val)


@pytest.mark.parametrize("sctype", COMPLEX_SCTYPES)
@pytest.mark.parametrize("other", _INCOMPATIBLE_VALUES)
@pytest.mark.parametrize(
    "op", [operator.lt, operator.le, operator.gt, operator.ge]
)
def test_comparison_ordering_with_incompatible_types(sctype, other, op):
  val = sctype(1 + 1j)
  equiv_val = np.complex64(1 + 1j)

  # Check if equiv_val raises TypeError
  try:
    op(equiv_val, other)
    equiv_raises = False
  except TypeError:
    equiv_raises = True

  if equiv_raises:
    with pytest.raises(TypeError):
      op(val, other)
  else:
    assert op(val, other) == op(equiv_val, other)

  # Reflected ordering
  try:
    op(other, equiv_val)
    equiv_reflected_raises = False
  except TypeError:
    equiv_reflected_raises = True

  if equiv_reflected_raises:
    with pytest.raises(TypeError):
      op(other, val)
  else:
    assert op(other, val) == op(other, equiv_val)


@pytest.mark.parametrize("sctype", COMPLEX_SCTYPES)
@pytest.mark.parametrize(
    "seq",
    [
        [],
        [1 + 1j, 2 + 2j],
        (1 + 1j, 2 + 2j),
        np.array([1 + 1j, 2 + 2j]),
    ],
)
@pytest.mark.parametrize(
    "op",
    [
        operator.eq,
        operator.ne,
        operator.lt,
        operator.le,
        operator.gt,
        operator.ge,
    ],
)
def test_comparison_with_sequences(sctype, seq, op):
  val = sctype(1 + 1j)
  equiv_val = np.complex64(1 + 1j)
  np.testing.assert_array_equal(op(val, seq), op(equiv_val, seq))
  np.testing.assert_array_equal(op(seq, val), op(seq, equiv_val))


@pytest.mark.parametrize("sctype", COMPLEX_SCTYPES)
@pytest.mark.parametrize(
    "ufunc",
    [
        np.logical_and,
        np.logical_or,
        np.logical_xor,
    ],
)
def test_logical_ufunc_reduce(sctype, ufunc):
  x = np.array([True, False, True], dtype=sctype)
  np.testing.assert_equal(
      ufunc.reduce(x),
      ufunc.reduce(x.astype(bool)),
  )


@pytest.mark.parametrize("sctype", COMPLEX_SCTYPES)
def test_accumulate_with_output_dtype(sctype):
  x = np.array([1 + 0j, 2 + 0j, 3 + 0j], dtype=sctype)
  res = np.multiply.accumulate(x, dtype=np.complex128)
  np.testing.assert_equal(res, np.multiply.accumulate(x.astype(np.complex128)))


@pytest.mark.parametrize("sctype", COMPLEX_SCTYPES)
@pytest.mark.parametrize("op,expected", [(np.add, 0), (np.multiply, 1)])
def test_zero_size_reduction(sctype, op, expected):
  x = np.array([], dtype=sctype)
  np.testing.assert_equal(op.reduce(x), sctype(expected))


@pytest.mark.parametrize("sctype", COMPLEX_SCTYPES)
def test_multi_axis_reduction_and_byteswap(sctype):
  x = np.array([[1 + 2j, 3 - 1j], [-1 + 0j, 2 + 1j]], dtype=sctype)
  res = np.sum(x)
  assert res.dtype == np.dtype(sctype)
  np.testing.assert_equal(res, sctype(np.sum(x.astype(np.complex64))))

  x_swapped = x.byteswap().view(x.dtype.newbyteorder())
  res_swapped = x_swapped + x
  assert res_swapped.dtype == np.dtype(sctype)
  np.testing.assert_array_equal(res_swapped, x + x)


@pytest.mark.skipif(
    np.lib.NumpyVersion(np.__version__) < "2.5.0",
    reason="complex32 inherits from np.complexfloating on NumPy >= 2.5.",
)
def test_complex32_inheritance_and_numpy_apis():
  assert issubclass(ml_dtypes.complex32, np.complexfloating)
  assert issubclass(ml_dtypes.complex32, np.inexact)
  assert issubclass(ml_dtypes.complex32, np.number)
  assert np.issubdtype(ml_dtypes.complex32, np.complexfloating)
  assert np.issubdtype(np.dtype(ml_dtypes.complex32), np.complexfloating)
  assert np.issubdtype(np.dtype(ml_dtypes.complex32), np.inexact)
  assert isinstance(ml_dtypes.complex32(1 + 2j), np.complexfloating)
  assert isinstance(ml_dtypes.complex32(1 + 2j), numbers.Complex)

  x = np.array([1 + 0j, 2 + 3j, np.nan + 0j], dtype=ml_dtypes.complex32)
  assert np.iscomplexobj(x)
  assert not np.isrealobj(x)
  np.testing.assert_array_equal(np.iscomplex(x[:2]), [False, True])
  np.testing.assert_array_equal(np.isreal(x[:2]), [True, False])

  # Array printing and dtype repr.
  assert np.dtype(ml_dtypes.complex32).name == "complex32"
  assert repr(np.dtype(ml_dtypes.complex32)) == "dtype(complex32)"
  _ = str(x)
  _ = repr(x)

  # NumPy functions that branch on complexfloating / inexact.
  np.testing.assert_allclose(
      np.angle(x[:2]), np.angle(x[:2].astype(np.complex64)), rtol=1e-2
  )
  np.testing.assert_array_equal(
      np.nan_to_num(x, nan=0.0),
      np.array([1 + 0j, 2 + 3j, 0 + 0j], dtype=ml_dtypes.complex32),
  )
  real_arr = np.array([1 + 0j, 2 + 0j], dtype=ml_dtypes.complex32)
  ric = np.real_if_close(real_arr)
  assert ric.dtype == np.float16
  np.testing.assert_array_equal(ric, np.array([1.0, 2.0], dtype=np.float16))

  # Masked arrays, nanfunctions, digitize, finfo, reductions.
  mx = ma.masked_array(x[:2], mask=[False, True])
  assert mx.dtype == np.dtype(ml_dtypes.complex32)
  assert np.finfo(ml_dtypes.complex32).dtype == np.float16
  np.testing.assert_allclose(
      np.nansum(x), np.nansum(x.astype(np.complex64)), rtol=1e-2
  )
  np.testing.assert_allclose(
      np.nanmean(x), np.nanmean(x.astype(np.complex64)), rtol=1e-2
  )
  np.testing.assert_allclose(
      np.nanvar(x), np.nanvar(x.astype(np.complex64)), rtol=1e-2
  )
  with pytest.raises(TypeError):
    np.digitize(x[:2], [0, 1, 2])
  _ = np.mean(x[:2])
  _ = np.var(x[:2])
  _ = np.std(x[:2])
  _ = np.allclose(x[:2], x[:2])
  _ = np.linalg.norm(x[:2])
  _ = np.fft.fft(x[:2])
