# Copyright 2022 The ml_dtypes Authors.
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

"""Test cases for int4 types."""

# pylint: disable=g-complex-comprehension

import contextlib
import copy
import operator
import pickle
import warnings

from absl.testing import absltest
from absl.testing import parameterized
import ml_dtypes
from multi_thread_utils import multi_threaded
import numpy as np

int1 = ml_dtypes.int1
int2 = ml_dtypes.int2
int4 = ml_dtypes.int4
uint1 = ml_dtypes.uint1
uint2 = ml_dtypes.uint2
uint4 = ml_dtypes.uint4

INTN_TYPES = [int1, int2, int4, uint1, uint2, uint4]

VALUES = {
    int1: list(range(-1, 1)),
    int2: list(range(-2, 2)),
    int4: list(range(-8, 8)),
    uint1: list(range(0, 2)),
    uint2: list(range(0, 4)),
    uint4: list(range(0, 16)),
}


@contextlib.contextmanager
def ignore_warning(**kw):
  with warnings.catch_warnings():
    warnings.filterwarnings("ignore", **kw)
    yield


# Tests for the Python scalar type
@multi_threaded(
    num_workers=3,
    skip_tests=[
        # warnings.catch_warnings is not thread-safe
        "testConstructFromComplex",
        "testConstructFromCLongDoubleBelowInteger",
    ],
)
class ScalarTest(parameterized.TestCase):

  @parameterized.product(scalar_type=INTN_TYPES)
  def testModuleName(self, scalar_type):
    self.assertEqual(scalar_type.__module__, "ml_dtypes")

  @parameterized.product(scalar_type=INTN_TYPES)
  def testPickleable(self, scalar_type):
    # https://github.com/jax-ml/jax/discussions/8505
    x = np.arange(10, dtype=scalar_type)
    serialized = pickle.dumps(x)
    x_out = pickle.loads(serialized)
    self.assertEqual(x_out.dtype, x.dtype)
    np.testing.assert_array_equal(x_out.astype(int), x.astype(int))

  @parameterized.product(
      scalar_type=INTN_TYPES,
      python_scalar=[int, float, np.float16, np.longdouble],
  )
  def testRoundTripToPythonScalar(self, scalar_type, python_scalar):
    for v in VALUES[scalar_type]:
      self.assertEqual(v, scalar_type(v))
      self.assertEqual(python_scalar(v), python_scalar(scalar_type(v)))
      self.assertEqual(
          scalar_type(v), scalar_type(python_scalar(scalar_type(v)))
      )

  @parameterized.product(scalar_type=INTN_TYPES)
  def testRoundTripNumpyTypes(self, scalar_type):
    for dtype in [np.int8, np.int32]:
      for f in VALUES[scalar_type]:
        self.assertEqual(dtype(f), dtype(scalar_type(dtype(f))))
        self.assertEqual(int(dtype(f)), int(scalar_type(dtype(f))))
        self.assertEqual(dtype(f), dtype(scalar_type(np.array(f, dtype))))

      np.testing.assert_equal(
          dtype(np.array(VALUES[scalar_type], scalar_type)),
          np.array(VALUES[scalar_type], dtype),
      )

  @parameterized.product(scalar_type=INTN_TYPES)
  def testStr(self, scalar_type):
    for value in VALUES[scalar_type]:
      self.assertEqual(str(value), str(scalar_type(value)))

  @parameterized.product(scalar_type=INTN_TYPES)
  def testRepr(self, scalar_type):
    for value in VALUES[scalar_type]:
      self.assertEqual(str(value), str(scalar_type(value)))

  @parameterized.product(scalar_type=INTN_TYPES)
  def testFormat(self, scalar_type):
    for value in VALUES[scalar_type]:
      val = scalar_type(value)
      self.assertEqual(f"{val}", f"{value}")
      self.assertEqual(f"{val:d}", f"{value:d}")
      self.assertEqual(f"{val:04d}", f"{value:04d}")
      self.assertEqual(f"{val:x}", f"{value:x}")
      self.assertEqual(f"{val:b}", f"{value:b}")
      self.assertEqual(f"{val:o}", f"{value:o}")
      self.assertEqual(f"{val:8d}", f"{value:8d}")
      self.assertEqual(format(val, "x"), format(value, "x"))
      self.assertEqual(format(val), format(value))

  @parameterized.product(scalar_type=INTN_TYPES)
  def testItem(self, scalar_type):
    v = -1 if scalar_type == int1 else 1
    self.assertIsInstance(scalar_type(v).item(), int)
    self.assertEqual(scalar_type(v).item(), v)

  @parameterized.product(scalar_type=INTN_TYPES)
  def testIndex(self, scalar_type):
    for v in VALUES[scalar_type]:
      out = operator.index(scalar_type(v))
      self.assertIs(type(out), int)
      self.assertEqual(v, out)
    zero = scalar_type(0)
    self.assertEqual("abc"[zero], "a")
    self.assertEqual(np.arange(1, 4)[zero], 1)
    self.assertEqual(list(range(zero)), [])

  @parameterized.product(scalar_type=INTN_TYPES)
  def testHash(self, scalar_type):
    for v in VALUES[scalar_type]:
      self.assertEqual(hash(v), hash(scalar_type(v)), msg=v)

  @parameterized.product(
      scalar_type=INTN_TYPES,
      op=[
          operator.le,
          operator.lt,
          operator.eq,
          operator.ne,
          operator.ge,
          operator.gt,
      ],
  )
  def testComparison(self, scalar_type, op):
    for v in VALUES[scalar_type]:
      for w in VALUES[scalar_type]:
        result = op(scalar_type(v), scalar_type(w))
        self.assertEqual(op(v, w), result)
        self.assertIsInstance(result, np.bool_)

  @parameterized.product(
      scalar_type=INTN_TYPES,
      op=[
          operator.neg,
          operator.pos,
      ],
  )
  def testUnop(self, scalar_type, op):
    for v in VALUES[scalar_type]:
      out = op(scalar_type(v))
      self.assertIsInstance(out, scalar_type)
      self.assertEqual(scalar_type(op(v)), out, msg=v)

  @parameterized.product(
      scalar_type=INTN_TYPES,
      op=[
          operator.add,
          operator.sub,
          operator.mul,
          operator.floordiv,
          operator.mod,
      ],
  )
  def testBinop(self, scalar_type, op):
    for v in VALUES[scalar_type]:
      for w in VALUES[scalar_type]:
        if w == 0 and op in [operator.floordiv, operator.mod]:
          with self.assertRaises(ZeroDivisionError):
            op(scalar_type(v), scalar_type(w))
        else:
          out = op(scalar_type(v), scalar_type(w))
          self.assertIsInstance(out, scalar_type)
          self.assertEqual(scalar_type(op(v, w)), out, msg=(v, w))

  @parameterized.product(scalar_type=INTN_TYPES)
  def testIssubdtype(self, scalar_type):
    # In the future, we may want to make these more specific (e.g. use
    # np.number or np.integer instead of np.generic) by changing the
    # base in RegisterIntNDtype.
    self.assertTrue(np.issubdtype(scalar_type, np.generic))
    self.assertTrue(np.issubdtype(np.dtype(scalar_type), np.generic))

  @parameterized.product(scalar_type=INTN_TYPES)
  def testCastToDtype(self, scalar_type):
    name = scalar_type.__name__
    dt = np.dtype(scalar_type)
    self.assertIs(dt.type, scalar_type)
    self.assertEqual(dt.name, name)
    self.assertEqual(repr(dt), f"dtype({name})")

  @parameterized.product(scalar_type=INTN_TYPES)
  def testCastFailure(self, scalar_type):
    with self.assertRaises(ValueError):
      scalar_type(np.nan)
    with self.assertRaises(OverflowError):
      scalar_type(np.inf)
    with self.assertRaises(OverflowError):
      scalar_type(1e10)
    with self.assertRaises(ValueError):
      np.array(np.nan, dtype=scalar_type)
    with self.assertRaises(OverflowError):
      np.array(np.inf, dtype=scalar_type)
    with self.assertRaises(OverflowError):
      np.array(1e10, dtype=scalar_type)
    # The message names the type.
    high = VALUES[scalar_type][-1]
    with self.assertRaisesRegex(OverflowError, scalar_type.__name__):
      scalar_type(float(high + 1))
    with self.assertRaisesRegex(OverflowError, scalar_type.__name__):
      scalar_type(np.float32(high + 1))
    with self.assertRaisesRegex(OverflowError, scalar_type.__name__):
      scalar_type(np.int64(high + 1))
    # But these shouldn't raise exceptions.
    with np.errstate(invalid="ignore"):
      np.array(np.nan).astype(scalar_type)
      np.array(np.inf).astype(scalar_type)
      np.array(1e10).astype(scalar_type)

  @parameterized.product(
      scalar_type=INTN_TYPES,
      other_type=INTN_TYPES + [ml_dtypes.bfloat16, ml_dtypes.float8_e4m3fn],
  )
  def testConstructFromOtherScalarTypes(self, scalar_type, other_type):
    low, high = min(VALUES[scalar_type]), max(VALUES[scalar_type])
    for v in VALUES.get(other_type, range(-2, 4)):
      other = other_type(v)
      if low <= v <= high:
        out = scalar_type(other)
        self.assertIsInstance(out, scalar_type)
        self.assertEqual(out, scalar_type(v))
      else:
        with self.assertRaisesRegex(OverflowError, scalar_type.__name__):
          scalar_type(other)

  @parameterized.product(scalar_type=INTN_TYPES)
  def testConstructFromBool(self, scalar_type):
    self.assertEqual(scalar_type(np.False_), scalar_type(0))
    if max(VALUES[scalar_type]) >= 1:
      self.assertEqual(scalar_type(np.True_), scalar_type(1))
    else:
      with self.assertRaises(OverflowError):
        scalar_type(np.True_)

  @parameterized.product(scalar_type=INTN_TYPES)
  def testConstructFromCustomFloat(self, scalar_type):
    # Same behavior as for other floats.
    bfloat16 = ml_dtypes.bfloat16
    low, high = min(VALUES[scalar_type]), max(VALUES[scalar_type])
    self.assertEqual(scalar_type(bfloat16(low - 0.5)), scalar_type(low))
    self.assertEqual(scalar_type(bfloat16(high + 0.5)), scalar_type(high))
    with self.assertRaises(ValueError):
      scalar_type(bfloat16(np.nan))
    with self.assertRaises(OverflowError):
      scalar_type(bfloat16(np.inf))

  @parameterized.product(
      scalar_type=INTN_TYPES,
      complex_type=[
          np.complex64,
          np.complex128,
          np.clongdouble,
          ml_dtypes.complex32,
      ],
  )
  def testConstructFromComplex(self, scalar_type, complex_type):
    for v in VALUES[scalar_type]:
      with self.assertWarns(np.exceptions.ComplexWarning):
        out = scalar_type(complex_type(v + 2j))
      self.assertEqual(out, scalar_type(v))

  @parameterized.product(scalar_type=INTN_TYPES)
  def testConstructFromCLongDoubleBelowInteger(self, scalar_type):
    if np.finfo(np.longdouble).nmant <= np.finfo(np.float64).nmant:
      self.skipTest("long double is not wider than double")
    # Rounding these to double would give the next integer up.
    low, high = min(VALUES[scalar_type]), max(VALUES[scalar_type])
    for v in range(low + 1, high + 2):
      below = np.nextafter(np.longdouble(v), np.longdouble(-np.inf))
      with self.assertWarns(np.exceptions.ComplexWarning):
        out = scalar_type(np.clongdouble(below + 1j))
      self.assertEqual(out, scalar_type(v - 1 if v > 0 else v))

  @parameterized.product(scalar_type=INTN_TYPES)
  def testConstructFromTimeScalars(self, scalar_type):
    # Values with an integer unit convert, as for np.int8 and bfloat16.
    high = max(VALUES[scalar_type])
    self.assertEqual(scalar_type(np.datetime64(high, "ns")), scalar_type(high))
    self.assertEqual(scalar_type(np.timedelta64(high, "s")), scalar_type(high))

  @parameterized.product(
      scalar_type=INTN_TYPES,
      value=[1 + 0j, np.void(b"\x01"), np.datetime64("2020-01-01")],
  )
  def testConstructFromUnsupportedType(self, scalar_type, value):
    with self.assertRaises(TypeError):
      scalar_type(value)

  @parameterized.product(
      scalar_type=INTN_TYPES, string_type=[str, np.str_, bytes, np.bytes_]
  )
  def testConstructFromString(self, scalar_type, string_type):
    def make(s):
      return string_type(s.encode() if issubclass(string_type, bytes) else s)

    for v in VALUES[scalar_type]:
      self.assertEqual(scalar_type(make(str(v))), scalar_type(v))
      self.assertEqual(scalar_type(make(hex(v))), scalar_type(v))
    for bad in ("", "not a number", "1.5"):
      with self.assertRaises(ValueError):
        scalar_type(make(bad))

  @parameterized.product(
      scalar_type=INTN_TYPES,
      float_type=[float, np.float64, np.float32, np.float16],
  )
  def testCastFloatTruncation(self, scalar_type, float_type):
    low = min(VALUES[scalar_type])
    high = max(VALUES[scalar_type])
    for x, expected in [(low - 0.5, low), (high + 0.5, high)]:
      val = float_type(x)
      self.assertEqual(scalar_type(val), scalar_type(expected))
      np.testing.assert_array_equal(
          np.array([val], dtype=scalar_type),
          np.array([expected], dtype=scalar_type),
      )
    for x in [low - 1.0, high + 1.0]:
      val = float_type(x)
      with self.assertRaises(OverflowError):
        scalar_type(val)
      if float_type is float:
        with self.assertRaises(OverflowError):
          np.array([val], dtype=scalar_type)

  _INCOMPATIBLE_VALUES = [
      None,
      "string",
      "",
      {},
      {"a": 1},
      object(),
  ]

  @parameterized.product(
      scalar_type=INTN_TYPES,
      other=_INCOMPATIBLE_VALUES,
      op=[operator.eq, operator.ne],
  )
  def testComparisonEqualityWithIncompatibleTypes(self, scalar_type, other, op):
    val = scalar_type(0)
    equiv_type = np.int32 if scalar_type in [int1, int2, int4] else np.uint32
    equiv_val = equiv_type(0)
    self.assertEqual(
        op(val, other),
        op(equiv_val, other),
        msg=f"EQ/NE: {scalar_type.__name__} vs {type(other).__name__}",
    )
    self.assertEqual(
        op(other, val),
        op(other, equiv_val),
        msg=(
            f"Reflected EQ/NE: {type(other).__name__} vs {scalar_type.__name__}"
        ),
    )

  @parameterized.product(
      scalar_type=INTN_TYPES,
      other=_INCOMPATIBLE_VALUES,
      op=[operator.lt, operator.le, operator.gt, operator.ge],
  )
  def testComparisonOrderingWithIncompatibleTypes(self, scalar_type, other, op):
    val = scalar_type(0)
    equiv_type = np.int32 if scalar_type in [int1, int2, int4] else np.uint32
    equiv_val = equiv_type(0)
    # Check if equiv_val raises TypeError
    try:
      op(equiv_val, other)
      equiv_raises = False
    except TypeError:
      equiv_raises = True

    if equiv_raises:
      with self.assertRaises(
          TypeError, msg=f"{val} {op.__name__} {repr(other)}"
      ):
        op(val, other)
    else:
      self.assertEqual(op(val, other), op(equiv_val, other))

    # Reflected ordering
    try:
      op(other, equiv_val)
      equiv_reflected_raises = False
    except TypeError:
      equiv_reflected_raises = True

    if equiv_reflected_raises:
      with self.assertRaises(
          TypeError, msg=f"{repr(other)} {op.__name__} {val}"
      ):
        op(other, val)
    else:
      self.assertEqual(op(other, val), op(other, equiv_val))

  @parameterized.product(
      scalar_type=INTN_TYPES,
      seq=[
          [],
          [0, 1],
          (0, 1),
          np.array([0, 1]),
      ],
      op=[
          operator.eq,
          operator.ne,
          operator.lt,
          operator.le,
          operator.gt,
          operator.ge,
      ],
  )
  def testComparisonWithSequences(self, scalar_type, seq, op):
    val = scalar_type(0)
    equiv_type = np.int32 if scalar_type in [int1, int2, int4] else np.uint32
    equiv_val = equiv_type(0)
    np.testing.assert_array_equal(op(val, seq), op(equiv_val, seq))
    np.testing.assert_array_equal(op(seq, val), op(seq, equiv_val))


@multi_threaded(
    num_workers=3,
    skip_tests=[
        "testBinaryUfuncs",
        "testDivideByZeroWarningAsError",  # warnings.catch_warnings is not thread-safe
        "testZeroSizeReduction",  # pytest 9.0.1's subtest appears not to be thread-safe
    ],
)
class ArrayTest(parameterized.TestCase):

  @parameterized.product(scalar_type=INTN_TYPES)
  def testDtype(self, scalar_type):
    self.assertEqual(scalar_type, np.dtype(scalar_type))

  @parameterized.product(scalar_type=INTN_TYPES)
  def testHash(self, scalar_type):
    h = hash(np.dtype(scalar_type))
    self.assertEqual(h, hash(np.dtype(scalar_type.dtype)))
    self.assertEqual(h, hash(np.dtype(scalar_type.__name__)))

  @parameterized.product(scalar_type=INTN_TYPES)
  def testDeepCopyDoesNotAlterHash(self, scalar_type):
    # For context, see https://github.com/jax-ml/jax/issues/4651. If the hash
    # value of the type descriptor is not initialized correctly, a deep copy
    # can change the type hash.
    dtype = np.dtype(scalar_type)
    h = hash(dtype)
    _ = copy.deepcopy(dtype)
    self.assertEqual(h, hash(dtype))

  @parameterized.product(scalar_type=INTN_TYPES)
  def testArray(self, scalar_type):
    if scalar_type == int1:
      x = np.array([[-1, 0, -1, 0]], dtype=scalar_type)
      self.assertEqual("[[-1 0 -1 0]]", str(x))
    elif scalar_type == uint1:
      x = np.array([[1, 1, 0, 1]], dtype=scalar_type)
      self.assertEqual("[[1 1 0 1]]", str(x))
    elif scalar_type == int2:
      x = np.array([[-2, 1, 0, 1]], dtype=scalar_type)
      self.assertEqual("[[-2 1 0 1]]", str(x))
    else:
      x = np.array([[1, 2, 3]], dtype=scalar_type)
      self.assertEqual("[[1 2 3]]", str(x))
    self.assertEqual(scalar_type, x.dtype)
    np.testing.assert_array_equal(x, x)
    self.assertTrue((x == x).all())  # pylint: disable=comparison-with-itself

  @parameterized.product(
      scalar_type=INTN_TYPES,
      ufunc=[np.nonzero, np.logical_not, np.argmax, np.argmin],
  )
  def testUnaryPredicateUfunc(self, scalar_type, ufunc):
    x = np.array(VALUES[scalar_type])
    y = np.array(VALUES[scalar_type], dtype=scalar_type)
    # Compute `ufunc(y)` first so we don't get lucky by reusing memory
    # initialized by `ufunc(x)`.
    y_result = ufunc(y)
    x_result = ufunc(x)
    np.testing.assert_array_equal(x_result, y_result)

  @parameterized.product(
      scalar_type=INTN_TYPES,
      ufunc=[
          np.less,
          np.less_equal,
          np.greater,
          np.greater_equal,
          np.equal,
          np.not_equal,
          np.logical_and,
          np.logical_or,
          np.logical_xor,
      ],
  )
  def testPredicateUfuncs(self, scalar_type, ufunc):
    x = np.array(VALUES[scalar_type])
    y = np.array(VALUES[scalar_type], dtype=scalar_type)
    np.testing.assert_array_equal(
        ufunc(x[:, None], x[None, :]),
        ufunc(y[:, None], y[None, :]),
    )

  @parameterized.product(
      scalar_type=INTN_TYPES,
      ufunc=[
          np.add,
          np.subtract,
          np.multiply,
          np.floor_divide,
          np.remainder,
      ],
  )
  @ignore_warning(category=RuntimeWarning, message="divide by zero encountered")
  def testBinaryUfuncs(self, scalar_type, ufunc):
    x = np.array(VALUES[scalar_type])
    y = np.array(VALUES[scalar_type], dtype=scalar_type)
    np.testing.assert_array_equal(
        ufunc(x[:, None], x[None, :]).astype(scalar_type),
        ufunc(y[:, None], y[None, :]),
    )

  @parameterized.product(
      scalar_type=INTN_TYPES,
      ufunc=[
          np.logical_and,
          np.logical_or,
          np.logical_xor,
      ],
  )
  def testLogicalUfuncReduce(self, scalar_type, ufunc):
    x = np.array([True, False, True], dtype=scalar_type)
    np.testing.assert_equal(
        ufunc.reduce(x),
        ufunc.reduce(x.astype(bool)),
    )

  @parameterized.parameters(INTN_TYPES)
  def testAccumulateWithOutputDtype(self, scalar_type):
    x = np.array([1, 2, 3], dtype=scalar_type)
    res = np.multiply.accumulate(x, dtype=np.int32)
    np.testing.assert_equal(res, np.multiply.accumulate(x.astype(np.int32)))

  @parameterized.parameters(INTN_TYPES)
  def testZeroSizeReduction(self, scalar_type):
    x = np.array([], dtype=scalar_type)
    for op, expected in [(np.add, 0), (np.multiply, 1)]:
      with self.subTest(op.__name__):
        np.testing.assert_equal(op.reduce(x), scalar_type(expected))

  @parameterized.parameters(INTN_TYPES)
  def testMultiAxisReductions(self, scalar_type):
    if scalar_type == int1:
      vals = [-1, 0]
    elif scalar_type == uint1:
      vals = [0, 1]
    else:
      vals = [1, 1]
    x = np.array([vals, vals], dtype=scalar_type)
    for op in [np.add, np.multiply]:
      res = op.reduce(x, axis=(0, 1))
      self.assertEqual(res.dtype, np.dtype(scalar_type))
      expected = np.asarray(op.reduce(x.astype(np.int32), axis=(0, 1))).astype(
          scalar_type
      )[()]
      np.testing.assert_equal(res, expected)

  @parameterized.parameters(INTN_TYPES)
  def testDivideByZeroWarningAsError(self, scalar_type):
    val = -1 if scalar_type is int1 else 1
    x = np.array([val, val], dtype=scalar_type)
    zero = np.array([0, 0], dtype=scalar_type)
    for op in [np.floor_divide, np.remainder]:
      with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        with np.errstate(divide="warn"):
          np.testing.assert_array_equal(
              op(x, zero), np.zeros(2, dtype=scalar_type)
          )
      self.assertLen(caught, 1)

      with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with np.errstate(divide="ignore"):
          np.testing.assert_array_equal(
              op(x, zero), np.zeros(2, dtype=scalar_type)
          )
        with np.errstate(divide="warn"):
          with self.assertRaises(RuntimeWarning):
            _ = op(x, zero)

      with np.errstate(divide="raise"):
        with self.assertRaises(FloatingPointError):
          _ = op(x, zero)

  @parameterized.parameters(INTN_TYPES)
  def testPythonIntOutOfBoundsComparison(self, scalar_type):
    x = np.array(VALUES[scalar_type], dtype=scalar_type)
    self.assertFalse(np.any(x == 1000))
    self.assertTrue(np.all(x != 1000))
    self.assertTrue(np.all(x < 1000))
    self.assertTrue(np.all(1000 > x))

  @parameterized.parameters(INTN_TYPES)
  def testUpperPaddingBits(self, scalar_type):
    bits = ml_dtypes.iinfo(scalar_type).bits
    mask = np.uint8((1 << bits) - 1)
    raw_bytes = np.arange(256, dtype=np.uint8)
    raw = raw_bytes.view(scalar_type)
    canonical = (raw_bytes & mask).view(scalar_type)

    def scalar_byte(v):
      return int(np.frombuffer(v, dtype=np.uint8)[0])

    probe_indices = [0, 1, int(mask), 0x80, 0xC0 | int(mask), 0xFF]
    for i in range(256):
      s = raw[i]
      cs = canonical[i]
      self.assertEqual(scalar_byte(s), i)
      self.assertEqual(int(s), int(cs))
      self.assertEqual(float(s), float(cs))
      self.assertEqual(bool(s), bool(cs))
      self.assertEqual(hash(s), hash(cs))
      self.assertEqual(repr(s), repr(cs))
      self.assertEqual(str(s), str(cs))
      self.assertEqual(format(s, "d"), format(cs, "d"))
      self.assertEqual(s.item(), cs.item())

      for out, exp in [
          (scalar_type(s), cs),
          (-s, -cs),
          (+s, +cs),
          (s + raw[0x81], cs + canonical[0x81]),
          (s - raw[0x81], cs - canonical[0x81]),
          (s * raw[0x81], cs * canonical[0x81]),
          (s // raw[0x81], cs // canonical[0x81]),
          (s % raw[0x81], cs % canonical[0x81]),
      ]:
        self.assertEqual(int(out), int(exp))

      dst = np.full(1, 0xFF, dtype=np.uint8).view(scalar_type)
      dst[0] = s
      self.assertEqual(int(dst[0]), int(cs))

      for j in probe_indices:
        t, ct = raw[j], canonical[j]
        for op in (
            operator.eq,
            operator.ne,
            operator.lt,
            operator.le,
            operator.gt,
            operator.ge,
        ):
          self.assertEqual(op(s, t), op(cs, ct))

    for op in (
        np.equal,
        np.not_equal,
        np.less,
        np.less_equal,
        np.greater,
        np.greater_equal,
        np.logical_and,
        np.logical_or,
        np.logical_xor,
    ):
      np.testing.assert_array_equal(
          op(raw[:, None], raw[None, :]),
          op(canonical[:, None], canonical[None, :]),
      )
    np.testing.assert_array_equal(
        np.logical_not(raw), np.logical_not(canonical)
    )
    np.testing.assert_array_equal(np.nonzero(raw)[0], np.nonzero(canonical)[0])
    np.testing.assert_array_equal(
        np.argsort(raw, kind="stable"), np.argsort(canonical, kind="stable")
    )
    np.testing.assert_array_equal(
        np.sort(raw).astype(np.int8), np.sort(canonical).astype(np.int8)
    )
    for r_slice, c_slice in [
        (raw, canonical),
        (raw[::-1], canonical[::-1]),
        (raw[128:], canonical[128:]),
    ]:
      self.assertEqual(np.argmax(r_slice), np.argmax(c_slice))
      self.assertEqual(np.argmin(r_slice), np.argmin(c_slice))
      self.assertEqual(
          int(np.dot(r_slice, r_slice[::-1])),
          int(np.dot(c_slice, c_slice[::-1])),
      )

    rhs_bytes = np.array([0x00, 0x01, int(mask), 0x80, 0x81, 0xFF], np.uint8)
    rhs_raw = rhs_bytes.view(scalar_type)
    rhs_can = (rhs_bytes & mask).view(scalar_type)
    with np.errstate(divide="ignore", invalid="ignore"):
      for op in (
          np.add,
          np.subtract,
          np.multiply,
          np.floor_divide,
          np.remainder,
          np.maximum,
          np.minimum,
          np.fmax,
          np.fmin,
          np.fmod,
          np.divide,
      ):
        np.testing.assert_array_equal(
            op(raw[:, None], rhs_raw[None, :]),
            op(canonical[:, None], rhs_can[None, :]),
        )
    for op in (np.add, np.multiply):
      self.assertEqual(
          int(op.reduce(raw[128:160])), int(op.reduce(canonical[128:160]))
      )


if __name__ == "__main__":
  absltest.main()
