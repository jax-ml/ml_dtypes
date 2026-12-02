/* Copyright 2022 The ml_dtypes Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#ifndef ML_DTYPES_COMMON_H_
#define ML_DTYPES_COMMON_H_

#include <Python.h>

#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <memory>

#include "Eigen/Core"
#include "ml_dtypes/_src/numpy.h"

#if defined(__GNUC__) || defined(__clang__)
#define ML_DTYPES_ALWAYS_INLINE __attribute__((always_inline)) inline
#else
#define ML_DTYPES_ALWAYS_INLINE inline
#endif

// Clang's `#pragma clang loop` turns failed optimization hints into
// `-Wpass-failed` warnings (errors under `-Werror`). Skip the hints in
// non-optimized, size-optimized (`-Os`), and sanitizer builds.
#if defined(__clang__) && defined(__OPTIMIZE__) &&                \
    !defined(__OPTIMIZE_SIZE__) && !defined(ADDRESS_SANITIZER) && \
    !defined(MEMORY_SANITIZER) && !defined(THREAD_SANITIZER) &&   \
    !defined(UNDEFINED_BEHAVIOR_SANITIZER) && !defined(HWADDRESS_SANITIZER)
#define ML_DTYPES_HAS_CLANG_LOOP_PRAGMAS 1
#else
#define ML_DTYPES_HAS_CLANG_LOOP_PRAGMAS 0
#endif

namespace ml_dtypes {

using half = Eigen::half;
using bfloat16 = Eigen::bfloat16;

// Runtime-dispatched SIMD targets in priority order:
//   X(Name, TargetAttr, VecBytes, Scalable, ProbeExpr)
inline bool InitCpuDispatch() {
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__)
  __builtin_cpu_init();
#endif
  return true;
}
#define ML_DTYPES_CPU_SUPPORTS(feature) \
  (::ml_dtypes::InitCpuDispatch() && __builtin_cpu_supports(feature))

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define ML_DTYPES_DISPATCH_TARGETS(X)                                \
  X(Avx512, "avx512f", 64, false, ML_DTYPES_CPU_SUPPORTS("avx512f")) \
  X(Avx2, "avx2", 32, false, ML_DTYPES_CPU_SUPPORTS("avx2"))
#elif defined(__aarch64__) && defined(__clang__) && !defined(__APPLE__) && \
    __clang_major__ >= 19
#define ML_DTYPES_DISPATCH_TARGETS(X) \
  X(Sve, "+sve", 16, true, ML_DTYPES_CPU_SUPPORTS("sve"))
#else
#define ML_DTYPES_DISPATCH_TARGETS(X)
#endif

#if ML_DTYPES_HAS_CLANG_LOOP_PRAGMAS
#define ML_DTYPES_PRAGMA(x) _Pragma(#x)
#define ML_DTYPES_VECTORIZE_WIDTH(width) \
  ML_DTYPES_PRAGMA(clang loop vectorize_width(width))
#define ML_DTYPES_VECTORIZE_WIDTH_SCALABLE(width) \
  ML_DTYPES_PRAGMA(clang loop vectorize_width(width, scalable))
#else
#define ML_DTYPES_VECTORIZE_WIDTH(width)
#define ML_DTYPES_VECTORIZE_WIDTH_SCALABLE(width)
#endif

#if ML_DTYPES_HAS_CLANG_LOOP_PRAGMAS
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpass-failed"
#endif
// Selects and caches a function pointer to the highest-priority SIMD target
// supported by the current CPU. `Kernel` must provide:
//   template <int kVecBytes, bool kScalable>
//   ML_DTYPES_ALWAYS_INLINE static Ret Run(Args...);
template <typename Kernel, typename Sig>
struct SimdDispatch;

template <typename Kernel, typename Ret, typename... Args>
struct SimdDispatch<Kernel, Ret(Args...)> {
  using Fn = Ret (*)(Args...);

  static Ret RunDefault(Args... args) {
    return Kernel::template Run<0, false>(args...);
  }

#define ML_DTYPES_DEFINE_SIMD_RUNNER(Name, TargetAttr, VecBytes, Scalable, \
                                     Probe)                                \
  __attribute__((target(TargetAttr), noinline)) static Ret Run##Name(      \
      Args... args) {                                                      \
    return Kernel::template Run<VecBytes, Scalable>(args...);              \
  }
  ML_DTYPES_DISPATCH_TARGETS(ML_DTYPES_DEFINE_SIMD_RUNNER)
#undef ML_DTYPES_DEFINE_SIMD_RUNNER

  static Fn Select() {
    static const Fn kFn = []() -> Fn {
#define ML_DTYPES_TRY_SIMD_TARGET(Name, TargetAttr, VecBytes, Scalable, Probe) \
  if (Probe) {                                                                 \
    return &Run##Name;                                                         \
  }
      ML_DTYPES_DISPATCH_TARGETS(ML_DTYPES_TRY_SIMD_TARGET)
#undef ML_DTYPES_TRY_SIMD_TARGET
      return &RunDefault;
    }();
    return kFn;
  }
};
#if ML_DTYPES_HAS_CLANG_LOOP_PRAGMAS
#pragma clang diagnostic pop
#endif

template <typename Kernel, typename Sig>
inline auto SelectSimdFn() -> typename SimdDispatch<Kernel, Sig>::Fn {
  return SimdDispatch<Kernel, Sig>::Select();
}

inline void ByteSwap16(void* value) {
  char* p = reinterpret_cast<char*>(value);
  std::swap(p[0], p[1]);
}

inline void ByteSwap32(void* value) {
  char* p = reinterpret_cast<char*>(value);
  std::swap(p[0], p[3]);
  std::swap(p[1], p[2]);
}

inline int CompareFloats(float fx, float fy) {
  if (fx < fy) {
    return -1;
  }
  if (fy < fx) {
    return 1;
  }
  // NaNs sort to the end.
  if (!Eigen::numext::isnan(fx) && Eigen::numext::isnan(fy)) {
    return -1;
  }
  if (Eigen::numext::isnan(fx) && !Eigen::numext::isnan(fy)) {
    return 1;
  }
  return 0;
}

struct PyDecrefDeleter {
  void operator()(PyObject* p) const { Py_DECREF(p); }
};

// Safe container for an owned PyObject. On destruction, the reference count of
// the contained object will be decremented.
using Safe_PyObjectPtr = std::unique_ptr<PyObject, PyDecrefDeleter>;
inline Safe_PyObjectPtr make_safe(PyObject* object) {
  return Safe_PyObjectPtr(object);
}

// Converts a Python int `arg` (negative iff `is_negative`) whose magnitude does
// not fit in `long long` to a double, rounding to odd: if the int is not
// exactly representable, the result is whichever of the two doubles bracketing
// it has an odd significand. A following round to nearest conversion to `float`
// or a narrower type then rounds only once (see RoundToOddFloat). Returns false
// with a Python error set on failure, raising OverflowError where `float(arg)`
// would.
inline bool PyLongToDoubleRoundToOdd(PyObject* arg, bool is_negative,
                                     double* out) {
  constexpr int kDoubleDigits = std::numeric_limits<double>::digits;
  // Raise OverflowError where `float(arg)` would, as NumPy scalars do.
  if (PyLong_AsDouble(arg) == -1.0 && PyErr_Occurred()) {
    return false;
  }
  Safe_PyObjectPtr magnitude = make_safe(PyNumber_Absolute(arg));
  if (!magnitude) {
    return false;
  }
  Safe_PyObjectPtr bit_length_obj =
      make_safe(PyObject_CallMethod(magnitude.get(), "bit_length", nullptr));
  if (!bit_length_obj) {
    return false;
  }
  const Py_ssize_t bit_length = PyLong_AsSsize_t(bit_length_obj.get());
  if (bit_length == -1 && PyErr_Occurred()) {
    return false;
  }
  // Keep the `kDoubleDigits` leading bits, and set the lowest of them if any of
  // the discarded bits are set.
  const Py_ssize_t shift =
      bit_length > kDoubleDigits ? bit_length - kDoubleDigits : 0;
  Safe_PyObjectPtr shift_obj = make_safe(PyLong_FromSsize_t(shift));
  if (!shift_obj) {
    return false;
  }
  Safe_PyObjectPtr leading =
      make_safe(PyNumber_Rshift(magnitude.get(), shift_obj.get()));
  if (!leading) {
    return false;
  }
  Safe_PyObjectPtr restored =
      make_safe(PyNumber_Lshift(leading.get(), shift_obj.get()));
  if (!restored) {
    return false;
  }
  const int exact =
      PyObject_RichCompareBool(restored.get(), magnitude.get(), Py_EQ);
  if (exact < 0) {
    return false;
  }
  uint64_t significand = PyLong_AsUnsignedLongLong(leading.get());
  if (PyErr_Occurred()) {
    return false;
  }
  significand |= exact ? 0 : 1;
  // `significand` has at most `kDoubleDigits` bits and `float(arg)` is finite,
  // so this is exact.
  double abs_value =
      std::ldexp(static_cast<double>(significand), static_cast<int>(shift));
  *out = is_negative ? -abs_value : abs_value;
  return true;
}

// Reads a NumPy scalar as the C type behind `numpy_type`. Returns false with a
// Python error set on failure.
template <typename C>
inline bool ReadNumpyScalar(PyObject* arg, int numpy_type, C* out) {
  PyArray_Descr* descr = PyArray_DescrFromType(numpy_type);
  if (descr == nullptr) {
    return false;
  }
  // Similar to our code, NumPy accepts the array to be nullptr here.
  const int result = PyDataType_GetArrFuncs(descr)->setitem(arg, out, nullptr);
  Py_DECREF(descr);
  return result >= 0;
}

template <typename T, typename Enable = void>
struct DtypeTraits {
  // static int Dtype() { return NPY_...; }  // Numpy type number for T.
  // static PyArray_DTypeMeta* DTypeMeta();  // Numpy DTypeMeta for T.
};

template <>
struct DtypeTraits<unsigned char> {
  static int Dtype() { return NPY_UBYTE; }
  static PyArray_DTypeMeta* DTypeMeta() { return &PyArray_UByteDType; }
};

template <>
struct DtypeTraits<unsigned short> {  // NOLINT
  static int Dtype() { return NPY_USHORT; }
  static PyArray_DTypeMeta* DTypeMeta() { return &PyArray_UShortDType; }
};

// We register "int", "long", and "long long" types for portability across
// Linux, where "int" and "long" are the same type, and Windows, where "long"
// and "longlong" are the same type.
template <>
struct DtypeTraits<unsigned int> {
  static int Dtype() { return NPY_UINT; }
  static PyArray_DTypeMeta* DTypeMeta() { return &PyArray_UIntDType; }
};

template <>
struct DtypeTraits<unsigned long> {  // NOLINT
  static int Dtype() { return NPY_ULONG; }
  static PyArray_DTypeMeta* DTypeMeta() { return &PyArray_ULongDType; }
};

template <>
struct DtypeTraits<unsigned long long> {  // NOLINT
  static int Dtype() { return NPY_ULONGLONG; }
  static PyArray_DTypeMeta* DTypeMeta() { return &PyArray_ULongLongDType; }
};

template <>
struct DtypeTraits<signed char> {
  static int Dtype() { return NPY_BYTE; }
  static PyArray_DTypeMeta* DTypeMeta() { return &PyArray_ByteDType; }
};

template <>
struct DtypeTraits<short> {  // NOLINT
  static int Dtype() { return NPY_SHORT; }
  static PyArray_DTypeMeta* DTypeMeta() { return &PyArray_ShortDType; }
};

template <>
struct DtypeTraits<int> {
  static int Dtype() { return NPY_INT; }
  static PyArray_DTypeMeta* DTypeMeta() { return &PyArray_IntDType; }
};

template <>
struct DtypeTraits<long> {  // NOLINT
  static int Dtype() { return NPY_LONG; }
  static PyArray_DTypeMeta* DTypeMeta() { return &PyArray_LongDType; }
};

template <>
struct DtypeTraits<long long> {  // NOLINT
  static int Dtype() { return NPY_LONGLONG; }
  static PyArray_DTypeMeta* DTypeMeta() { return &PyArray_LongLongDType; }
};

template <>
struct DtypeTraits<bool> {
  static int Dtype() { return NPY_BOOL; }
  static PyArray_DTypeMeta* DTypeMeta() { return &PyArray_BoolDType; }
};

template <>
struct DtypeTraits<ml_dtypes::half> {
  static int Dtype() { return NPY_HALF; }
  static PyArray_DTypeMeta* DTypeMeta() { return &PyArray_HalfDType; }
};

template <>
struct DtypeTraits<float> {
  static int Dtype() { return NPY_FLOAT; }
  static PyArray_DTypeMeta* DTypeMeta() { return &PyArray_FloatDType; }
};

template <>
struct DtypeTraits<double> {
  static int Dtype() { return NPY_DOUBLE; }
  static PyArray_DTypeMeta* DTypeMeta() { return &PyArray_DoubleDType; }
};

template <>
struct DtypeTraits<long double> {
  static int Dtype() { return NPY_LONGDOUBLE; }
  static PyArray_DTypeMeta* DTypeMeta() { return &PyArray_LongDoubleDType; }
};

template <>
struct DtypeTraits<std::complex<float>> {
  static int Dtype() { return NPY_CFLOAT; }
  static PyArray_DTypeMeta* DTypeMeta() { return &PyArray_CFloatDType; }
};

template <>
struct DtypeTraits<std::complex<double>> {
  static int Dtype() { return NPY_CDOUBLE; }
  static PyArray_DTypeMeta* DTypeMeta() { return &PyArray_CDoubleDType; }
};

template <>
struct DtypeTraits<std::complex<long double>> {
  static int Dtype() { return NPY_CLONGDOUBLE; }
  static PyArray_DTypeMeta* DTypeMeta() { return &PyArray_CLongDoubleDType; }
};

}  // namespace ml_dtypes

#endif  // ML_DTYPES_COMMON_H_
