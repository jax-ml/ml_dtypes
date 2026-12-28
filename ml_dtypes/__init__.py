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

__version__ = "0.7.0"
__all__ = [
    "__version__",
    "bfloat16",
    "finfo",
    "bcomplex32",
    "complex32",
    "float4_e2m1fn",
    "float6_e2m3fn",
    "float6_e3m2fn",
    "float8_e3m4",
    "float8_e4m3",
    "float8_e4m3b11fnuz",
    "float8_e4m3fn",
    "float8_e4m3fnuz",
    "float8_e5m2",
    "float8_e5m2fnuz",
    "float8_e5m3fnu",
    "float8_e8m0fnu",
    "iinfo",
    "int1",
    "int2",
    "int4",
    "uint1",
    "uint2",
    "uint4",
    "real",
    "imag",
]

import typing as _typing

from ml_dtypes._finfo import finfo
from ml_dtypes._iinfo import iinfo
import numpy as _np

if _typing.TYPE_CHECKING:
  _T = _typing.TypeVar("_T", bound="_MlDtype")

  # np.generic.__new__, and __init__ in older NumPy versions, are marked
  # @abstractmethod in NumPy's type stubs, so overriding them here ensures the
  # scalar subclasses are treated as concrete (instantiable) classes by type
  # checkers.
  # TODO(jakevdp, hawkinsp): make these scalar types inherit from np.floating,
  # np.integer, etc. once the C extension types do.
  class _MlDtype(_np.generic):

    def __init__(self, /, *args: _typing.Any, **kwargs: _typing.Any) -> None:
      ...

    def __new__(
        cls: type[_T], /, *args: _typing.Any, **kwargs: _typing.Any
    ) -> _T:
      ...

  class _MlIntDtype(_MlDtype):

    def __index__(self) -> int:
      ...

  # pylint: disable=invalid-name
  class bcomplex32(_MlDtype):
    ...

  class bfloat16(_MlDtype):
    ...

  class complex32(_np.complexfloating[_typing.Any, _typing.Any]):
    ...

  class float4_e2m1fn(_MlDtype):
    ...

  class float6_e2m3fn(_MlDtype):
    ...

  class float6_e3m2fn(_MlDtype):
    ...

  class float8_e3m4(_MlDtype):
    ...

  class float8_e4m3(_MlDtype):
    ...

  class float8_e4m3b11fnuz(_MlDtype):
    ...

  class float8_e4m3fn(_MlDtype):
    ...

  class float8_e4m3fnuz(_MlDtype):
    ...

  class float8_e5m2(_MlDtype):
    ...

  class float8_e5m2fnuz(_MlDtype):
    ...

  class float8_e5m3fnu(_MlDtype):
    ...

  class float8_e8m0fnu(_MlDtype):
    ...

  class int1(_MlIntDtype):
    ...

  class int2(_MlIntDtype):
    ...

  class int4(_MlIntDtype):
    ...

  class uint1(_MlIntDtype):
    ...

  class uint2(_MlIntDtype):
    ...

  class uint4(_MlIntDtype):
    ...

  # pylint: enable=invalid-name
else:
  # pylint: disable=g-import-not-at-top
  from ml_dtypes._ml_dtypes_ext import bcomplex32
  from ml_dtypes._ml_dtypes_ext import bfloat16
  from ml_dtypes._ml_dtypes_ext import complex32
  from ml_dtypes._ml_dtypes_ext import float4_e2m1fn
  from ml_dtypes._ml_dtypes_ext import float6_e2m3fn
  from ml_dtypes._ml_dtypes_ext import float6_e3m2fn
  from ml_dtypes._ml_dtypes_ext import float8_e3m4
  from ml_dtypes._ml_dtypes_ext import float8_e4m3
  from ml_dtypes._ml_dtypes_ext import float8_e4m3b11fnuz
  from ml_dtypes._ml_dtypes_ext import float8_e4m3fn
  from ml_dtypes._ml_dtypes_ext import float8_e4m3fnuz
  from ml_dtypes._ml_dtypes_ext import float8_e5m2
  from ml_dtypes._ml_dtypes_ext import float8_e5m2fnuz
  from ml_dtypes._ml_dtypes_ext import float8_e5m3fnu
  from ml_dtypes._ml_dtypes_ext import float8_e8m0fnu
  from ml_dtypes._ml_dtypes_ext import int1
  from ml_dtypes._ml_dtypes_ext import int2
  from ml_dtypes._ml_dtypes_ext import int4
  from ml_dtypes._ml_dtypes_ext import uint1
  from ml_dtypes._ml_dtypes_ext import uint2
  from ml_dtypes._ml_dtypes_ext import uint4
  # pylint: enable=g-import-not-at-top

bcomplex32.__doc__ = (
    "A 4-byte complex number composed of two bfloat16 values.\n\n"
    "On NumPy <2.5, use ml_dtypes.real() and ml_dtypes.imag() instead of "
    "array.real and array.imag."
)
complex32.__doc__ = (
    "A 4-byte complex number composed of two float16 values.\n\n"
    "On NumPy <2.5, use ml_dtypes.real() and ml_dtypes.imag() instead of "
    "array.real and array.imag."
)


def real(x: _np.ndarray) -> _np.ndarray:
  """Return the real part of a complex array.

  This is a helper that uses `x.real` except for NumPy arrays of
  bcomplex32 or complex32. NumPy cannot correctly understand that these
  are complex dtypes as of NumPy 2.4 at least.

  Args:
    x: The input array.

  Returns:
    The real part of the input array.
  """
  if isinstance(x, _np.ndarray):
    # Use a view. We add an axes to ensure it is contiguous.
    if x.dtype.type is bcomplex32:
      return x[..., None].view(bfloat16)[..., 0]
    elif x.dtype.type is complex32:
      return x[..., None].view(_np.float16)[..., 0]

  # Otherwise, assume everything is OK with just using the normal `.real`
  return x.real


def imag(x: _np.ndarray) -> _np.ndarray:
  """Return the imaginary part of a complex array.

  This is a helper that uses `x.imag` except for NumPy arrays of
  bcomplex32 or complex32. NumPy cannot correctly understand that these
  are complex dtypes as of NumPy 2.4 at least.

  Args:
    x: The input array.

  Returns:
    The imaginary part of the input array.
  """
  if isinstance(x, _np.ndarray):
    # Use a view. We add an axes to ensure it is contiguous.
    if x.dtype.type is bcomplex32:
      return x[..., None].view(bfloat16)[..., 1]
    elif x.dtype.type is complex32:
      return x[..., None].view(_np.float16)[..., 1]

  # Otherwise, assume everything is OK with just using the normal `.imag`
  return x.imag


_DLPACK_TYPES = [
    # (DLDataTypeCode, bits) -> dtype
    ((4, 16), bfloat16),  # kDLBfloat
    ((18, 32), bcomplex32),  # kDLBcomplex
    ((5, 32), complex32),  # kDLComplex
    ((7, 8), float8_e3m4),  # kDLFloat8_e3m4
    ((8, 8), float8_e4m3),  # kDLFloat8_e4m3
    ((9, 8), float8_e4m3b11fnuz),  # kDLFloat8_e4m3b11fnuz
    ((10, 8), float8_e4m3fn),  # kDLFloat8_e4m3fn
    ((11, 8), float8_e4m3fnuz),  # kDLFloat8_e4m3fnuz
    ((12, 8), float8_e5m2),  # kDLFloat8_e5m2
    ((13, 8), float8_e5m2fnuz),  # kDLFloat8_e5m2fnuz
    ((14, 8), float8_e8m0fnu),  # kDLFloat8_e8m0fnu
]

if _np.lib.NumpyVersion(_np.__version__) >= "2.5.0":
  for _key, _dt in _DLPACK_TYPES:
    # Note: If there is a conflicting registration, NumPy may raise a ValueError.
    # If this ever becomes an issue in practice, consider warning or ignoring it.
    _np.dtypes.register_dlpack_dtype(_key, _np.dtype(_dt))
