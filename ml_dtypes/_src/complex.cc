/* Copyright 2026 The ml_dtypes Authors.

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

#include "ml_dtypes/_src/complex.h"

#include <Python.h>

#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <sstream>
#include <type_traits>
#include <vector>

#include "Eigen/Core"
#include "ml_dtypes/_src/casts.h"
#include "ml_dtypes/_src/common.h"
#include "ml_dtypes/_src/dtype_common.h"
#include "ml_dtypes/_src/floats.h"
#include "ml_dtypes/_src/ints.h"
#include "ml_dtypes/_src/numpy.h"
#include "ml_dtypes/_src/ufuncs.h"
#include "ml_dtypes/include/complex_types.h"

#undef copysign  // TODO(ddunleavy): temporary fix for Windows bazel build
                 // Possible this has to do with numpy.h being included before
                 // system headers and in bfloat16.{cc,h}?

namespace ml_dtypes {

template <typename T>
int CustomComplexType<T>::npy_type = NPY_NOTYPE;
template <typename T>
PyObject* CustomComplexType<T>::type_ptr = nullptr;
template <typename T>
PyArray_Descr* CustomComplexType<T>::npy_descr = nullptr;
template <typename T>
PyArray_DTypeMeta* CustomComplexType<T>::dtype_meta = nullptr;

namespace {

// Representation of a Python custom float object.
template <typename T>
struct PyCustomComplex {
  PyObject_HEAD;  // Python object header
  T value;
};

// Returns true if 'object' is a PyCustomComplex.
template <typename T>
bool PyCustomComplex_Check(PyObject* object) {
  return PyObject_IsInstance(object, CustomComplexType<T>::type_ptr);
}

// Extracts the value of a PyCustomComplex object.
template <typename T>
T PyCustomComplex_CustomComplex(PyObject* object) {
  return reinterpret_cast<PyCustomComplex<T>*>(object)->value;
}

// Constructs a PyCustomComplex object from PyCustomComplex<T>::T.
template <typename T>
Safe_PyObjectPtr PyCustomComplex_FromT(T x) {
  PyTypeObject* type =
      reinterpret_cast<PyTypeObject*>(CustomComplexType<T>::type_ptr);
  Safe_PyObjectPtr ref = make_safe(type->tp_alloc(type, 0));
  PyCustomComplex<T>* p = reinterpret_cast<PyCustomComplex<T>*>(ref.get());
  if (p) {
    p->value = x;
  }
  return ref;
}

inline const std::complex<double> to_cpp(const Py_complex& p) {
  return *reinterpret_cast<const std::complex<double>*>(&p);
}

inline const Py_complex to_python(const std::complex<double> p) {
  return Py_complex{p.real(), p.imag()};
}

bool IsComplexOrStringArg(PyObject* arg) {
  if (PyComplex_Check(arg) || PyUnicode_Check(arg) || PyBytes_Check(arg) ||
      PyCustomComplex_Check<bcomplex32>(arg) ||
      PyCustomComplex_Check<complex32>(arg) ||
      PyArray_IsScalar(arg, ComplexFloating) ||
      PyArray_IsScalar(arg, Flexible)) {
    return true;
  }
  if (PyArray_IsZeroDim(arg)) {
    PyArrayObject* arr = reinterpret_cast<PyArrayObject*>(arg);
    const int type_num = PyArray_TYPE(arr);
    if (PyDataType_ISCOMPLEX(PyArray_DESCR(arr)) ||
        PyDataType_ISFLEXIBLE(PyArray_DESCR(arr)) ||
        type_num == CustomComplexType<bcomplex32>::Dtype() ||
        type_num == CustomComplexType<complex32>::Dtype()) {
      return true;
    }
  }
  return false;
}

// Converts a real Python object or 0-d array to `RealT`. Returns true on
// success, false otherwise (with a Python error set if conversion failed).
template <typename RealT>
bool CastToReal(PyObject* arg, RealT* output) {
  if (IsComplexOrStringArg(arg)) {
    return false;
  }
  if (PyFloat_Check(arg)) {
    double d = PyFloat_AsDouble(arg);
    if (PyErr_Occurred()) {
      return false;
    }
    *output = static_cast<RealT>(NarrowToFloat(d));
    return true;
  }
  if (PyLong_Check(arg)) {
    // Read as long long: a long is only 32 bits on Windows.
    int overflow;
    long long l = PyLong_AsLongLongAndOverflow(arg, &overflow);  // NOLINT
    if (PyErr_Occurred()) {
      return false;
    }
    if (overflow != 0) {
      double d;
      if (!PyLongToDoubleRoundToOdd(arg, overflow < 0, &d)) {
        return false;
      }
      *output = static_cast<RealT>(NarrowToFloat(d));
      return true;
    }
    *output = static_cast<RealT>(NarrowToFloat(l));
    return true;
  }
  if (PyArray_IsScalar(arg, Generic)) {
    // Read numeric scalars at full width and narrow with NarrowToFloat so
    // scalar construction rounds once, matching array casts.
    if (PyArray_IsScalar(arg, UnsignedInteger)) {
      unsigned long long value;  // NOLINT
      if (!ReadNumpyScalar(arg, NPY_ULONGLONG, &value)) {
        return false;
      }
      *output = static_cast<RealT>(NarrowToFloat(value));
    } else if (PyArray_IsScalar(arg, Integer)) {
      long long value;  // NOLINT
      if (!ReadNumpyScalar(arg, NPY_LONGLONG, &value)) {
        return false;
      }
      *output = static_cast<RealT>(NarrowToFloat(value));
    } else if (PyArray_IsScalar(arg, LongDouble)) {
      long double value;
      if (!ReadNumpyScalar(arg, NPY_LONGDOUBLE, &value)) {
        return false;
      }
      *output = static_cast<RealT>(NarrowToFloat(value));
    } else {
      double value;
      if (!ReadNumpyScalar(arg, NPY_DOUBLE, &value)) {
        return false;
      }
      *output = static_cast<RealT>(NarrowToFloat(value));
    }
    return true;
  }
  if (PyArray_IsZeroDim(arg)) {
    Safe_PyObjectPtr ref;
    PyArrayObject* arr = reinterpret_cast<PyArrayObject*>(arg);
    if (PyArray_TYPE(arr) != DtypeTraits<RealT>::Dtype()) {
      ref = make_safe(PyArray_Cast(arr, DtypeTraits<RealT>::Dtype()));
      if (PyErr_Occurred()) {
        return false;
      }
      arr = reinterpret_cast<PyArrayObject*>(ref.get());
    }
    *output = *reinterpret_cast<RealT*>(PyArray_DATA(arr));
    return true;
  }
  return false;
}

// Converts a Python object to a reduced complex value. Returns true on success,
// returns false and reports a Python error on failure.
template <typename T>
bool CastToCustomComplex(PyObject* arg, T* output) {
  using real_type = typename T::value_type;

  if (PyCustomComplex_Check<T>(arg)) {
    *output = PyCustomComplex_CustomComplex<T>(arg);
    return true;
  }
  if (PyComplex_Check(arg)) {
    std::complex<double> c = to_cpp(PyComplex_AsCComplex(arg));
    if (PyErr_Occurred()) {
      return false;
    }
    *output = T(static_cast<real_type>(NarrowToFloat(c.real())),
                static_cast<real_type>(NarrowToFloat(c.imag())));
    return true;
  }
  if (PyArray_IsZeroDim(arg)) {
    Safe_PyObjectPtr ref;
    PyArrayObject* arr = reinterpret_cast<PyArrayObject*>(arg);
    if (PyArray_TYPE(arr) != CustomComplexType<T>::Dtype()) {
      ref = make_safe(PyArray_Cast(arr, CustomComplexType<T>::Dtype()));
      if (PyErr_Occurred()) {
        return false;
      }
      arg = ref.get();
      arr = reinterpret_cast<PyArrayObject*>(arg);
    }
    *output = *reinterpret_cast<T*>(PyArray_DATA(arr));
    return true;
  }
  real_type real_val;
  if (CastToReal<real_type>(arg, &real_val)) {
    *output = T(real_val, static_cast<real_type>(0));
    return true;
  }
  if (PyErr_Occurred()) {
    return false;
  }
  if (PyArray_IsScalar(arg, Generic)) {
    // Handle complex and string/flexible NumPy scalars.
    if (PyArray_IsScalar(arg, CLongDouble)) {
      std::complex<long double> value;
      if (!ReadNumpyScalar(arg, NPY_CLONGDOUBLE, &value)) {
        return false;
      }
      *output = T(static_cast<real_type>(NarrowToFloat(value.real())),
                  static_cast<real_type>(NarrowToFloat(value.imag())));
    } else {
      std::complex<double> value;
      if (!ReadNumpyScalar(arg, NPY_CDOUBLE, &value)) {
        return false;
      }
      *output = T(static_cast<real_type>(NarrowToFloat(value.real())),
                  static_cast<real_type>(NarrowToFloat(value.imag())));
    }
    return true;
  }
  return false;
}

template <typename T>
bool SafeCastToCustomComplex(PyObject* arg, T* output) {
  if (PyCustomComplex_Check<T>(arg)) {
    *output = PyCustomComplex_CustomComplex<T>(arg);
    return true;
  }
  return false;
}

// Converts a PyReduceFloat into a PyInt.
template <typename T>
PyObject* PyCustomComplex_Int(PyObject* self) {
  if (GiveComplexWarning() < 0) {
    return nullptr;
  }
  T x = PyCustomComplex_CustomComplex<T>(self);
  return PyLong_FromDouble(static_cast<double>(static_cast<float>(x.real())));
}

// Converts a PyReduceFloat into a PyInt.
template <typename T>
PyObject* PyCustomComplex_Float(PyObject* self) {
  if (GiveComplexWarning() < 0) {
    return nullptr;
  }
  T x = PyCustomComplex_CustomComplex<T>(self);
  return PyFloat_FromDouble(static_cast<float>(x.real()));
}

// Converts to Python complex.
template <typename T>
PyObject* PyCustomComplex_Complex(PyObject* self, PyObject*) {
  T x = PyCustomComplex_CustomComplex<T>(self);
  std::complex<float> c = static_cast<std::complex<float>>(x);
  return PyComplex_FromDoubles(c.real(), c.imag());
}

// Negates a PyCustomComplex.
template <typename T>
PyObject* PyCustomComplex_Negative(PyObject* self) {
  T x = PyCustomComplex_CustomComplex<T>(self);
  return PyCustomComplex_FromT<T>(-x).release();
}

template <typename T>
PyObject* PyCustomComplex_Add(PyObject* a, PyObject* b) {
  T x, y;
  if (SafeCastToCustomComplex<T>(a, &x) && SafeCastToCustomComplex<T>(b, &y)) {
    return PyCustomComplex_FromT<T>(x + y).release();
  }
  return PyArray_Type.tp_as_number->nb_add(a, b);
}

template <typename T>
PyObject* PyCustomComplex_Subtract(PyObject* a, PyObject* b) {
  T x, y;
  if (SafeCastToCustomComplex<T>(a, &x) && SafeCastToCustomComplex<T>(b, &y)) {
    return PyCustomComplex_FromT<T>(x - y).release();
  }
  return PyArray_Type.tp_as_number->nb_subtract(a, b);
}

template <typename T>
PyObject* PyCustomComplex_Multiply(PyObject* a, PyObject* b) {
  T x, y;
  if (SafeCastToCustomComplex<T>(a, &x) && SafeCastToCustomComplex<T>(b, &y)) {
    return PyCustomComplex_FromT<T>(x * y).release();
  }
  return PyArray_Type.tp_as_number->nb_multiply(a, b);
}

template <typename T>
PyObject* PyCustomComplex_TrueDivide(PyObject* a, PyObject* b) {
  T x, y;
  if (SafeCastToCustomComplex<T>(a, &x) && SafeCastToCustomComplex<T>(b, &y)) {
    return PyCustomComplex_FromT<T>(x / y).release();
  }
  return PyArray_Type.tp_as_number->nb_true_divide(a, b);
}

// Constructs a new PyCustomComplex.
template <typename T>
PyObject* PyCustomComplex_New(PyTypeObject* type, PyObject* args,
                              PyObject* kwds) {
  T value;

  if (kwds && PyDict_Size(kwds)) {
    PyErr_SetString(PyExc_TypeError, "constructor takes no keyword arguments");
    return nullptr;
  }
  Py_ssize_t size = PyTuple_Size(args);
  if (size == 2) {
    PyObject* real_arg = PyTuple_GetItem(args, 0);
    PyObject* imag_arg = PyTuple_GetItem(args, 1);
    if (IsComplexOrStringArg(real_arg)) {
      PyErr_Format(
          PyExc_TypeError, "%s() argument 'real' must be a real number, not %s",
          CustomComplexTraits<T>::kTypeName, Py_TYPE(real_arg)->tp_name);
      return nullptr;
    }
    if (IsComplexOrStringArg(imag_arg)) {
      PyErr_Format(
          PyExc_TypeError, "%s() argument 'imag' must be a real number, not %s",
          CustomComplexTraits<T>::kTypeName, Py_TYPE(imag_arg)->tp_name);
      return nullptr;
    }
    using real_type = typename T::value_type;
    real_type real_val, imag_val;
    // Convert real numeric arguments directly so 64 bit integers and longdouble
    // scalars are not narrowed to double via PyComplex_Type.tp_new first.
    if (CastToReal<real_type>(real_arg, &real_val) &&
        CastToReal<real_type>(imag_arg, &imag_val)) {
      return PyCustomComplex_FromT<T>(T(real_val, imag_val)).release();
    }
    if (PyErr_Occurred()) {
      return nullptr;
    }
    Safe_PyObjectPtr c =
        make_safe(PyComplex_Type.tp_new(&PyComplex_Type, args, kwds));
    if (!c) {
      return nullptr;
    }
    if (CastToCustomComplex<T>(c.get(), &value)) {
      return PyCustomComplex_FromT<T>(value).release();
    }
    if (PyErr_Occurred()) {
      return nullptr;
    }
    PyErr_Format(PyExc_TypeError,
                 "expected number as argument to %s constructor",
                 CustomComplexTraits<T>::kTypeName);
    return nullptr;
  } else if (size != 1) {
    PyErr_Format(PyExc_TypeError,
                 "expected number as argument to %s constructor",
                 CustomComplexTraits<T>::kTypeName);
    return nullptr;
  }
  PyObject* arg = PyTuple_GetItem(args, 0);

  if (PyCustomComplex_Check<T>(arg)) {
    Py_INCREF(arg);
    return arg;
  } else if (CastToCustomComplex<T>(arg, &value)) {
    return PyCustomComplex_FromT<T>(value).release();
  } else if (PyErr_Occurred()) {
    return nullptr;
  } else if (PyArray_Check(arg)) {
    PyArrayObject* arr = reinterpret_cast<PyArrayObject*>(arg);
    if (PyArray_TYPE(arr) != CustomComplexType<T>::Dtype()) {
      return PyArray_Cast(arr, CustomComplexType<T>::Dtype());
    } else {
      Py_INCREF(arg);
      return arg;
    }
  } else if (PyUnicode_Check(arg) || PyBytes_Check(arg)) {
    // Parse float from string, then cast to T.
    Safe_PyObjectPtr f =
        make_safe(PyComplex_Type.tp_new(&PyComplex_Type, args, kwds));
    if (!f) {
      return nullptr;
    }
    if (CastToCustomComplex<T>(f.get(), &value)) {
      return PyCustomComplex_FromT<T>(value).release();
    }
    if (PyErr_Occurred()) {
      return nullptr;
    }
  }
  PyErr_Format(PyExc_TypeError, "expected number, got %s",
               Py_TYPE(arg)->tp_name);
  return nullptr;
}

// Comparisons on PyCustomComplexes.
template <typename T>
PyObject* PyCustomComplex_RichCompare(PyObject* a, PyObject* b, int op) {
  T x, y;
  if (!SafeCastToCustomComplex<T>(a, &x) ||
      !SafeCastToCustomComplex<T>(b, &y)) {
    if ((op == Py_EQ || op == Py_NE) &&
        (PyUnicode_Check(b) || PyBytes_Check(b) ||
         (!PyNumber_Check(b) && !PyArray_Check(b) && !PySequence_Check(b)))) {
      Py_RETURN_NOTIMPLEMENTED;
    }
    return PyGenericArrType_Type.tp_richcompare(a, b, op);
  }
  bool result;
  switch (op) {
    case Py_LT:
      result = x < y;
      break;
    case Py_LE:
      result = x <= y;
      break;
    case Py_EQ:
      result = x == y;
      break;
    case Py_NE:
      result = x != y;
      break;
    case Py_GT:
      result = x > y;
      break;
    case Py_GE:
      result = x >= y;
      break;
    default:
      PyErr_SetString(PyExc_ValueError, "Invalid op type");
      return nullptr;
  }
  PyArrayScalar_RETURN_BOOL_FROM_LONG(result);
}

// Implementation of repr() for PyCustomComplex.
template <typename T>
PyObject* PyCustomComplex_Repr(PyObject* self) {
  T x = reinterpret_cast<PyCustomComplex<T>*>(self)->value;
  float real = static_cast<float>(x.real());
  float imag = static_cast<float>(x.imag());
  std::ostringstream s;
  bool print_real = real != 0 || std::signbit(real);
  if (print_real) {
    // Print real part (but not if it's positive zero)
    s << "(" << (std::isnan(real) ? std::abs(real) : real);
    if (!std::signbit(imag) || std::isnan(imag)) {
      s << "+";
    }
  }
  s << (std::isnan(imag) ? std::abs(imag) : imag) << "j";
  if (print_real) {
    s << ")";
  }
  return PyUnicode_FromString(s.str().c_str());
}

// Implementation of str() for PyCustomComplex.
template <typename T>
PyObject* PyCustomComplex_Str(PyObject* self) {
  return PyCustomComplex_Repr<T>(self);
}

#ifndef PyHASH_IMAG  // Made public without _ Python 3.13
#define PyHASH_IMAG 1000003UL
#endif

// _Py_HashDouble changed its prototype for Python 3.10 so we use an overload to
// handle the two possibilities.
// NOLINTNEXTLINE(clang-diagnostic-unused-function)
inline Py_hash_t ComplexHashImpl(Py_hash_t (*hash_double)(PyObject*, double),
                                 PyObject* self, std::complex<double> value) {
  Py_hash_t hashreal = hash_double(self, value.real());
  if (hashreal == -1) {
    return -1;
  }
  Py_hash_t hashimag = hash_double(self, value.imag());
  if (hashimag == -1) {
    return -1;
  }
  Py_hash_t combined =
      static_cast<Py_hash_t>(static_cast<Py_uhash_t>(hashreal) +
                             PyHASH_IMAG * static_cast<Py_uhash_t>(hashimag));
  if (combined == -1) {
    return -2;
  }
  return combined;
}

// NOLINTNEXTLINE(clang-diagnostic-unused-function)
inline Py_hash_t ComplexHashImpl(Py_hash_t (*hash_double)(double),
                                 PyObject* self, std::complex<double> value) {
  Py_hash_t hashreal = hash_double(value.real());
  if (hashreal == -1) {
    return -1;
  }
  Py_hash_t hashimag = hash_double(value.imag());
  if (hashimag == -1) {
    return -1;
  }
  Py_hash_t combined =
      static_cast<Py_hash_t>(static_cast<Py_uhash_t>(hashreal) +
                             PyHASH_IMAG * static_cast<Py_uhash_t>(hashimag));
  if (combined == -1) {
    return -2;
  }
  return combined;
}

// Hash function for PyCustomComplex.
template <typename T>
Py_hash_t PyCustomComplex_Hash(PyObject* self) {
  T x = reinterpret_cast<PyCustomComplex<T>*>(self)->value;
  return ComplexHashImpl(&_Py_HashDouble, self, to_system(x));
}

template <typename T>
PyObject* PyCustomComplex_Real(PyObject* self, PyObject*) {
  typename T::value_type val =
      reinterpret_cast<PyCustomComplex<T>*>(self)->value.real();
  return make_safe(PyArray_Scalar(
                       &val, CustomFloatType<typename T::value_type>::npy_descr,
                       nullptr))
      .release();
}
template <typename T>
PyObject* PyCustomComplex_Imag(PyObject* self, PyObject*) {
  typename T::value_type val =
      reinterpret_cast<PyCustomComplex<T>*>(self)->value.imag();
  return make_safe(PyArray_Scalar(
                       &val, CustomFloatType<typename T::value_type>::npy_descr,
                       nullptr))
      .release();
}

// We need explicit specializations for complex32 to create the NumPy
// owned scalars. (At least unless we define `PyCustomFloat_FromT` for it.)
template <>
PyObject* PyCustomComplex_Real<complex32>(PyObject* self, PyObject*) {
  half val = reinterpret_cast<PyCustomComplex<complex32>*>(self)->value.real();

  PyArray_Descr* descr = PyArray_DescrFromType(NPY_FLOAT16);
  auto scalar = make_safe(PyArray_Scalar(&val, descr, NULL));
  Py_DECREF(descr);
  return scalar.release();
}
template <>
PyObject* PyCustomComplex_Imag<complex32>(PyObject* self, PyObject*) {
  half val = reinterpret_cast<PyCustomComplex<complex32>*>(self)->value.imag();

  PyArray_Descr* descr = PyArray_DescrFromType(NPY_FLOAT16);
  auto scalar = make_safe(PyArray_Scalar(&val, descr, NULL));
  Py_DECREF(descr);
  return scalar.release();
}

// Format function for PyCustomComplex.
template <typename T>
PyObject* PyCustomComplex_Format(PyObject* self, PyObject* format_spec) {
  if (!PyUnicode_Check(format_spec)) {
    PyErr_Format(PyExc_TypeError, "__format__() argument 1 must be str, not %s",
                 Py_TYPE(format_spec)->tp_name);
    return nullptr;
  }
  PyObject* c = PyCustomComplex_Complex<T>(self, nullptr);
  if (!c) {
    return nullptr;
  }
  PyObject* result = PyObject_Format(c, format_spec);
  Py_DECREF(c);
  return result;
}

}  // namespace

template <typename T>
PyMethodDef CustomComplexType<T>::methods[] = {
    {"__complex__", reinterpret_cast<PyCFunction>(PyCustomComplex_Complex<T>),
     METH_NOARGS, "Convert to Python complex"},
    {"__format__", reinterpret_cast<PyCFunction>(PyCustomComplex_Format<T>),
     METH_O, "Format a custom complex value."},
    {NULL, NULL, 0, NULL}};

template <typename T>
PyGetSetDef CustomComplexType<T>::getset[] = {
    {"real", reinterpret_cast<getter>(PyCustomComplex_Real<T>), NULL, NULL,
     NULL},
    {"imag", reinterpret_cast<getter>(PyCustomComplex_Imag<T>), NULL, NULL,
     NULL},
    {NULL, NULL, NULL, NULL, NULL}};

template <typename T>
PyType_Slot CustomComplexType<T>::type_slots[] = {
    {Py_tp_new, reinterpret_cast<void*>(PyCustomComplex_New<T>)},
    {Py_tp_repr, reinterpret_cast<void*>(PyCustomComplex_Repr<T>)},
    {Py_tp_hash, reinterpret_cast<void*>(PyCustomComplex_Hash<T>)},
    {Py_tp_str, reinterpret_cast<void*>(PyCustomComplex_Str<T>)},
    {Py_tp_doc, reinterpret_cast<void*>(
                    const_cast<char*>(CustomComplexTraits<T>::kTpDoc))},
    {Py_tp_richcompare,
     reinterpret_cast<void*>(PyCustomComplex_RichCompare<T>)},
    {Py_nb_add, reinterpret_cast<void*>(PyCustomComplex_Add<T>)},
    {Py_nb_subtract, reinterpret_cast<void*>(PyCustomComplex_Subtract<T>)},
    {Py_nb_multiply, reinterpret_cast<void*>(PyCustomComplex_Multiply<T>)},
    {Py_nb_negative, reinterpret_cast<void*>(PyCustomComplex_Negative<T>)},
    {Py_nb_int, reinterpret_cast<void*>(PyCustomComplex_Int<T>)},
    {Py_nb_float, reinterpret_cast<void*>(PyCustomComplex_Float<T>)},
    {Py_tp_methods, reinterpret_cast<void*>(CustomComplexType<T>::methods)},
    {Py_tp_getset, reinterpret_cast<void*>(CustomComplexType<T>::getset)},
    {0, nullptr},
};

template <typename T>
PyType_Spec CustomComplexType<T>::type_spec = {
    /*.name=*/CustomComplexTraits<T>::kQualifiedTypeName,
    /*.basicsize=*/static_cast<int>(sizeof(PyCustomComplex<T>)),
    /*.itemsize=*/0,
    /*.flags=*/Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    /*.slots=*/CustomComplexType<T>::type_slots,
};

// Numpy support
template <typename T>
PyArray_ArrFuncs CustomComplexType<T>::arr_funcs;

namespace {

// Constructs the legacy NumPy 1.x descriptor prototype for custom complex
// types.
//
// Note on kind and type character in NumPy 1.x:
// 1. Custom complex types use kind='V' (Void) to avoid conflation with NumPy's
//    built-in complex dtypes. The exception is complex32, which uses kind='c'
//    as the standard complex float16 type.
// 2. Type characters ('K' for bcomplex32, 'J' for complex32) are assigned on a
//    best-effort basis; 'E' was already used by bfloat16.
template <typename T>
PyArray_DescrProto GetCustomComplexDescrProto() {
  return {
      PyObject_HEAD_INIT(nullptr)
      /*typeobj=*/nullptr,  // Filled in later
      /*kind=*/std::is_same_v<T, complex32> ? 'c' : 'V',
      /*type=*/CustomComplexTraits<T>::kNumPy1DescrType,
      /*byteorder=*/'=',
      /*flags=*/NPY_USE_SETITEM,
      /*type_num=*/0,
      /*elsize=*/sizeof(T),
      /*alignment=*/alignof(T),
      /*subarray=*/nullptr,
      /*fields=*/nullptr,
      /*names=*/nullptr,
      /*f=*/&CustomComplexType<T>::arr_funcs,
      /*metadata=*/nullptr,
      /*c_metadata=*/nullptr,
      /*hash=*/-1,  // -1 means "not computed yet".
  };
}

// Implementations of NumPy array methods.

// Swaps the byte order of each complex component.
template <typename T>
void ByteSwapComplexComponents(void* value) {
  using real_type = typename T::value_type;
  static_assert(sizeof(T) == 2 * sizeof(real_type),
                "complex value must contain exactly two components");
  static_assert(sizeof(real_type) == sizeof(int16_t) ||
                    sizeof(real_type) == sizeof(int8_t),
                "Not supported");

  if constexpr (sizeof(real_type) == sizeof(int16_t)) {
    char* data = reinterpret_cast<char*>(value);
    ByteSwap16(data);
    ByteSwap16(data + sizeof(real_type));
  }
}

// Reads a value using the descriptor's byte order.
template <typename T>
static PyObject* NPyCustomComplex_NewStyleGetItem(PyArray_Descr* descr,
                                                  char* data) {
  T x;
  memcpy(&x, data, sizeof(T));
  if (!PyDataType_ISNOTSWAPPED(descr)) {
    ByteSwapComplexComponents<T>(&x);
  }
  return PyComplex_FromCComplex(to_python(static_cast<std::complex<float>>(x)));
}

// Writes a value using the descriptor's byte order.
template <typename T>
static int NPyCustomComplex_NewStyleSetItem(PyArray_Descr* descr,
                                            PyObject* item, char* data) {
  T x;
  if (!CastToCustomComplex<T>(item, &x)) {
    if (PyErr_Occurred()) {
      return -1;
    }
    PyErr_Format(PyExc_TypeError, "expected number, got %s",
                 Py_TYPE(item)->tp_name);
    return -1;
  }
  if (!PyDataType_ISNOTSWAPPED(descr)) {
    ByteSwapComplexComponents<T>(&x);
  }
  memcpy(data, &x, sizeof(T));
  return 0;
}

template <typename T>
PyObject* NPyCustomComplex_GetItem(void* data, void* arr) {
  PyArray_Descr* descr = arr == nullptr
                             ? CustomComplexType<T>::npy_descr
                             : PyArray_DESCR(static_cast<PyArrayObject*>(arr));
  return NPyCustomComplex_NewStyleGetItem<T>(descr, static_cast<char*>(data));
}

template <typename T>
int NPyCustomComplex_SetItem(PyObject* item, void* data, void* arr) {
  PyArray_Descr* descr = arr == nullptr
                             ? CustomComplexType<T>::npy_descr
                             : PyArray_DESCR(static_cast<PyArrayObject*>(arr));
  return NPyCustomComplex_NewStyleSetItem<T>(descr, item,
                                             static_cast<char*>(data));
}

// TODO: If float ocmpare supports byte-swapping this'll be wrong.
template <typename T>
int NPyCustomComplex_Compare(const void* a, const void* b, void* arr) {
  T x;
  memcpy(&x, a, sizeof(T));

  T y;
  memcpy(&y, b, sizeof(T));

  const float xr = static_cast<float>(x.real());
  const float xi = static_cast<float>(x.imag());
  const float yr = static_cast<float>(y.real());
  const float yi = static_cast<float>(y.imag());
  // NumPy orders non-NaNs, imaginary NaNs, real NaNs, then two NaNs.
  const int x_nan = 2 * Eigen::numext::isnan(xr) + Eigen::numext::isnan(xi);
  const int y_nan = 2 * Eigen::numext::isnan(yr) + Eigen::numext::isnan(yi);
  if (x_nan != y_nan) {
    return x_nan < y_nan ? -1 : 1;
  }
  int res = CompareFloats(xr, yr);
  if (res != 0) {
    return res;
  }
  return CompareFloats(xi, yi);
}

template <typename T>
void NPyCustomComplex_CopySwapN(void* dstv, npy_intp dstride, void* srcv,
                                npy_intp sstride, npy_intp n, int swap,
                                void* arr) {
  char* dst = reinterpret_cast<char*>(dstv);
  char* src = reinterpret_cast<char*>(srcv);

  if (src) {
    if (swap) {
      for (npy_intp i = 0; i < n; i++) {
        char* r = dst + dstride * i;
        memcpy(r, src + sstride * i, sizeof(T));
        ByteSwapComplexComponents<T>(r);
      }
    } else if (dstride == sizeof(T) && sstride == sizeof(T)) {
      memcpy(dst, src, n * sizeof(T));
    } else if (sstride == 0) {
      FillStrided<T>(dst, dstride, src, n);
    } else {
      for (npy_intp i = 0; i < n; i++) {
        memcpy(dst + dstride * i, src + sstride * i, sizeof(T));
      }
    }
  } else if (swap) {
    // In-place swap when src is NULL
    for (npy_intp i = 0; i < n; i++) {
      ByteSwapComplexComponents<T>(dst + dstride * i);
    }
  }
}

template <typename T>
void NPyCustomComplex_CopySwap(void* dst, void* src, int swap, void* arr) {
  if (src) {
    memcpy(dst, src, sizeof(T));
  }
  if (swap) {
    ByteSwapComplexComponents<T>(dst);
  }
}

template <typename T>
npy_bool NPyCustomComplex_NonZero(void* data, void* arr) {
  T x;
  memcpy(&x, data, sizeof(x));
  return x != static_cast<T>(0);
}

template <typename T>
int NPyCustomComplex_Fill(void* buffer_raw, npy_intp length, void* ignored) {
  T* const buffer = reinterpret_cast<T*>(buffer_raw);
  const auto start = static_cast<std::complex<float>>(buffer[0]);
  const auto delta = static_cast<std::complex<float>>(buffer[1]) - start;
  for (npy_intp i = 2; i < length; ++i) {
    buffer[i] = static_cast<T>(start + static_cast<float>(i) * delta);
  }
  return 0;
}

template <typename T>
void NPyCustomComplex_DotFunc(void* ip1, npy_intp is1, void* ip2, npy_intp is2,
                              void* op, npy_intp n, void* arr) {
  char* c1 = reinterpret_cast<char*>(ip1);
  char* c2 = reinterpret_cast<char*>(ip2);
  std::complex<float> acc = 0.0f;
  for (npy_intp i = 0; i < n; ++i) {
    T* const b1 = reinterpret_cast<T*>(c1);
    T* const b2 = reinterpret_cast<T*>(c2);
    acc += static_cast<std::complex<float>>(*b1) *
           static_cast<std::complex<float>>(*b2);
    c1 += is1;
    c2 += is2;
  }
  T* out = reinterpret_cast<T*>(op);
  *out = static_cast<T>(acc);
}

// Finds the first extremum of `n` contiguous values. Like NumPy, orders the
// values lexicographically and returns the first value with a NaN component if
// there is one.
template <typename T, bool kIsMax>
int NPyCustomComplex_ArgExtremumFunc(void* data, npy_intp n, npy_intp* ind,
                                     void* arr) {
  const T* bdata = reinterpret_cast<const T*>(data);
  float best_real = 0.0f;
  float best_imag = 0.0f;
  for (npy_intp i = 0; i < n; ++i) {
    const float real = static_cast<float>(bdata[i].real());
    const float imag = static_cast<float>(bdata[i].imag());
    if (Eigen::numext::isnan(real) || Eigen::numext::isnan(imag)) {
      *ind = i;
      break;
    }
    const bool is_better =
        kIsMax ? real > best_real || (real == best_real && imag > best_imag)
               : real < best_real || (real == best_real && imag < best_imag);
    if (i == 0 || is_better) {
      best_real = real;
      best_imag = imag;
      *ind = i;
    }
  }
  return 0;
}

template <typename T>
bool RegisterComplexUFuncs(PyObject* numpy) {
  bool ok =
      RegisterUFunc<UFunc<ufuncs::Add<T>, T, T, T>>(numpy, "add") &&
      RegisterUFunc<UFunc<ufuncs::Subtract<T>, T, T, T>>(numpy, "subtract") &&
      RegisterUFunc<UFunc<ufuncs::Multiply<T>, T, T, T>>(numpy, "multiply") &&
      RegisterUFunc<UFunc<ufuncs::TrueDivide<T>, T, T, T>>(numpy, "divide") &&
      RegisterUFunc<UFunc<ufuncs::Negative<T>, T, T>>(numpy, "negative") &&
      RegisterUFunc<UFunc<ufuncs::Positive<T>, T, T>>(numpy, "positive") &&
      RegisterUFunc<UFunc<ufuncs::Power<T>, T, T, T>>(numpy, "power") &&
      RegisterUFunc<UFunc<ufuncs::Power<T>, T, T, T>>(numpy, "float_power") &&
      RegisterUFunc<UFunc<ufuncs::Abs<T>, typename T::value_type, T>>(
          numpy, "absolute") &&
      RegisterUFunc<UFunc<ufuncs::Rint<T>, T, T>>(numpy, "rint") &&
      // NumPy defines the complex signum as z/|z|.
      RegisterUFunc<UFunc<ufuncs::Sign<T>, T, T>>(numpy, "sign") &&
      RegisterUFunc<UFunc<ufuncs::Conjugate<T>, T, T>>(numpy, "conjugate") &&
      RegisterUFunc<UFunc<ufuncs::Exp<T>, T, T>>(numpy, "exp") &&
      RegisterUFunc<UFunc<ufuncs::Exp2<T>, T, T>>(numpy, "exp2") &&
      RegisterUFunc<UFunc<ufuncs::Expm1<T>, T, T>>(numpy, "expm1") &&
      RegisterUFunc<UFunc<ufuncs::Log<T>, T, T>>(numpy, "log") &&
      RegisterUFunc<UFunc<ufuncs::Log2<T>, T, T>>(numpy, "log2") &&
      RegisterUFunc<UFunc<ufuncs::Log10<T>, T, T>>(numpy, "log10") &&
      RegisterUFunc<UFunc<ufuncs::Log1p<T>, T, T>>(numpy, "log1p") &&
      RegisterUFunc<UFunc<ufuncs::Sqrt<T>, T, T>>(numpy, "sqrt") &&
      RegisterUFunc<UFunc<ufuncs::Square<T>, T, T>>(numpy, "square") &&
      RegisterUFunc<UFunc<ufuncs::Reciprocal<T>, T, T>>(numpy, "reciprocal") &&

      // Trigonometric functions
      RegisterUFunc<UFunc<ufuncs::Sin<T>, T, T>>(numpy, "sin") &&
      RegisterUFunc<UFunc<ufuncs::Cos<T>, T, T>>(numpy, "cos") &&
      RegisterUFunc<UFunc<ufuncs::Tan<T>, T, T>>(numpy, "tan") &&
      RegisterUFunc<UFunc<ufuncs::Arcsin<T>, T, T>>(numpy, "arcsin") &&
      RegisterUFunc<UFunc<ufuncs::Arccos<T>, T, T>>(numpy, "arccos") &&
      RegisterUFunc<UFunc<ufuncs::Arctan<T>, T, T>>(numpy, "arctan") &&
      RegisterUFunc<UFunc<ufuncs::Sinh<T>, T, T>>(numpy, "sinh") &&
      RegisterUFunc<UFunc<ufuncs::Cosh<T>, T, T>>(numpy, "cosh") &&
      RegisterUFunc<UFunc<ufuncs::Tanh<T>, T, T>>(numpy, "tanh") &&
      RegisterUFunc<UFunc<ufuncs::Arcsinh<T>, T, T>>(numpy, "arcsinh") &&
      RegisterUFunc<UFunc<ufuncs::Arccosh<T>, T, T>>(numpy, "arccosh") &&
      RegisterUFunc<UFunc<ufuncs::Arctanh<T>, T, T>>(numpy, "arctanh") &&

      // Comparison functions
      RegisterUFunc<UFunc<ufuncs::Eq<T>, bool, T, T>>(numpy, "equal") &&
      RegisterUFunc<UFunc<ufuncs::Ne<T>, bool, T, T>>(numpy, "not_equal") &&
      RegisterUFunc<UFunc<ufuncs::Lt<T>, bool, T, T>>(numpy, "less") &&
      RegisterUFunc<UFunc<ufuncs::Gt<T>, bool, T, T>>(numpy, "greater") &&
      RegisterUFunc<UFunc<ufuncs::Le<T>, bool, T, T>>(numpy, "less_equal") &&
      RegisterUFunc<UFunc<ufuncs::Ge<T>, bool, T, T>>(numpy, "greater_equal") &&
      RegisterUFunc<UFunc<ufuncs::Maximum<T>, T, T, T>>(numpy, "maximum") &&
      RegisterUFunc<UFunc<ufuncs::Minimum<T>, T, T, T>>(numpy, "minimum") &&
      RegisterUFunc<UFunc<ufuncs::Fmax<T>, T, T, T>>(numpy, "fmax") &&
      RegisterUFunc<UFunc<ufuncs::Fmin<T>, T, T, T>>(numpy, "fmin") &&
      RegisterUFunc<UFunc<ufuncs::LogicalAnd<T>, bool, T, T>>(numpy,
                                                              "logical_and") &&
      RegisterUFunc<UFunc<ufuncs::LogicalOr<T>, bool, T, T>>(numpy,
                                                             "logical_or") &&
      RegisterUFunc<UFunc<ufuncs::LogicalXor<T>, bool, T, T>>(numpy,
                                                              "logical_xor") &&
      RegisterUFunc<UFunc<ufuncs::LogicalNot<T>, bool, T>>(numpy,
                                                           "logical_not") &&

      // Floating point functions
      RegisterUFunc<UFunc<ufuncs::IsFinite<T>, bool, T>>(numpy, "isfinite") &&
      RegisterUFunc<UFunc<ufuncs::IsInf<T>, bool, T>>(numpy, "isinf") &&
      RegisterUFunc<UFunc<ufuncs::IsNan<T>, bool, T>>(numpy, "isnan");

  return ok;
}

// Match NumPy's built-in complex real/imag loops. Array properties normally
// use view_offset; the strided loop supports direct ufunc execution.
template <bool real_part>
static NPY_CASTING complex_to_real_resolve_descriptors(
    struct PyArrayMethodObject_tag* self, PyArray_DTypeMeta* const dtypes[2],
    PyArray_Descr* const given_descrs[2], PyArray_Descr* loop_descrs[2],
    npy_intp* view_offset) {
  Py_INCREF(given_descrs[0]);
  loop_descrs[0] = given_descrs[0];
  Py_INCREF(dtypes[1]->singleton);
  loop_descrs[1] = dtypes[1]->singleton;

  if (PyDataType_ISBYTESWAPPED(loop_descrs[0])) {
    Py_SETREF(loop_descrs[1],
              PyArray_DescrNewByteorder(loop_descrs[1], NPY_SWAP));
    if (loop_descrs[1] == NULL) {
      Py_DECREF(loop_descrs[0]);
      return _NPY_ERROR_OCCURRED_IN_CAST;
    }
  }
  if constexpr (real_part) {
    *view_offset = 0;
  } else {
    *view_offset = PyDataType_ELSIZE(loop_descrs[1]);
  }
  return NPY_NO_CASTING;
}

/* We shouldn't normally use it, but define a simple loop anyway. */
template <typename T, bool real_part>
static int extract_complex_part_loop(PyArrayMethod_Context* context,
                                     char* const data[],
                                     npy_intp const dimensions[],
                                     npy_intp const strides[],
                                     NpyAuxData* auxdata) {
  using real_type = typename T::value_type;
  // Both complex_to_real_resolve_descriptors' view_offset (0 for real,
  // sizeof(real_type) for imag) and this loop's reinterpret-based extraction
  // assume a complex element is exactly two consecutive real_type halves with
  // no padding. Guard that invariant at compile time per instantiated type.
  static_assert(sizeof(T) == 2 * sizeof(real_type),
                "complex element must be exactly two value_types, no padding");
  static_assert(std::is_standard_layout_v<T>,
                "complex element must be standard-layout so reinterpret-based "
                "real/imag extraction is well-defined");
  static_assert(alignof(T) == alignof(real_type),
                "complex alignment must match its half-type alignment");
  npy_intp N = dimensions[0];
  char* in = data[0];
  char* out = data[1];
  npy_intp istride = strides[0];
  npy_intp ostride = strides[1];

  if constexpr (!real_part) {
    in += sizeof(real_type);
  }

  while (N--) {
    real_type value = *reinterpret_cast<real_type*>(in);
    *reinterpret_cast<real_type*>(out) = value;
    in += istride;
    out += ostride;
  }
  return 0;
}

template <typename T, bool real_part>
int RegisterRealImag(PyArray_DTypeMeta* complex_dtype) {
  using real_type = typename T::value_type;
  static_assert(
      std::is_same_v<decltype(&complex_to_real_resolve_descriptors<real_part>),
                     PyArrayMethod_ResolveDescriptors*>,
      "resolver must match NumPy's public callback type");
  Safe_PyObjectPtr real_descr = make_safe(
      (PyObject*)PyArray_DescrFromType(DtypeTraits<real_type>::Dtype()));
  if (!real_descr) {
    return -1;
  }

  PyType_Slot meth_slots[] = {
      {NPY_METH_resolve_descriptors,
       (void*)&complex_to_real_resolve_descriptors<real_part>},
      {NPY_METH_strided_loop, (void*)&extract_complex_part_loop<T, real_part>},
      {0, nullptr},
  };
  PyArray_DTypeMeta* dtypes[2] = {complex_dtype, NPY_DTYPE(real_descr.get())};
  PyArrayMethod_Spec meth_spec;
  meth_spec.name = "generic_real_imag_loop";
  meth_spec.flags = NPY_METH_NO_FLOATINGPOINT_ERRORS;
  meth_spec.nin = 1;
  meth_spec.nout = 1;
  meth_spec.dtypes = dtypes;
  meth_spec.slots = meth_slots;
  meth_spec.casting = NPY_NO_CASTING;
  constexpr const char* ufunc_name = real_part ? "real" : "imag";
  PyUFunc_LoopSlot loop_slots[] = {
      {ufunc_name, &meth_spec},
      {nullptr, nullptr},
  };
  return PyUFunc_AddLoopsFromSpecs(loop_slots);
}

template <typename T>
int RegisterRealAndImag(PyArray_DTypeMeta* complex_dtype) {
  // real()/imag() helpers landed in NumPy 2.5 (NPY_2_5_API_VERSION == 0x16).
  // Gate registration on the runtime API version so older NumPy skips it.
  if (PyArray_RUNTIME_VERSION < 0x16) {
    return 0;
  }
  if (RegisterRealImag<T, true>(complex_dtype) < 0) {
    return -1;
  }
  return RegisterRealImag<T, false>(complex_dtype);
}

// DType promotion.

template <typename T>
static PyArray_DTypeMeta* NPyCustomComplex_CommonDType(
    PyArray_DTypeMeta* cls, PyArray_DTypeMeta* other) {
  if (cls == other) {
    Py_INCREF(cls);
    return cls;
  }
  // Python abstract scalars defer to the concrete type.
  if (other == &PyArray_PyLongDType || other == &PyArray_PyFloatDType ||
      other == &PyArray_PyComplexDType) {
    Py_INCREF(cls);
    return cls;
  }

  // Both component types fit in float32.
  using real_type = typename T::value_type;

  if (PyTypeNum_ISINTEGER(other->type_num)) {
    // Both component types represent every int8/uint8 value exactly.
    if (other->type_num == NPY_BYTE || other->type_num == NPY_UBYTE) {
      Py_INCREF(cls);
      return cls;
    }
    // Wider integers follow the built-in complex64 promotion rules.
    return PyArray_CommonDType(&PyArray_CFloatDType, other);
  }

  switch (other->type_num) {
    case NPY_BOOL:
      Py_INCREF(cls);
      return cls;
    case NPY_HALF:
      if constexpr (CustomFloatSafeTo<half, real_type>()) {
        Py_INCREF(cls);
        return cls;
      }
      [[fallthrough]];
    case NPY_FLOAT:
      Py_INCREF(&PyArray_CFloatDType);
      return &PyArray_CFloatDType;
    case NPY_DOUBLE:
      Py_INCREF(&PyArray_CDoubleDType);
      return &PyArray_CDoubleDType;
    case NPY_LONGDOUBLE:
      Py_INCREF(&PyArray_CLongDoubleDType);
      return &PyArray_CLongDoubleDType;
    case NPY_CFLOAT:
    case NPY_CDOUBLE:
    case NPY_CLONGDOUBLE:
      Py_INCREF(other);
      return other;
    default:
      break;
  }

  // Custom float: stay complex when our real component holds it exactly,
  // otherwise widen to complex64.
  if (PyArray_DTypeMeta* common =
          CommonCustomFloatDType<real_type>(cls, other)) {
    if (common == cls) {
      Py_INCREF(cls);
      return cls;
    }
    Py_INCREF(&PyArray_CFloatDType);
    return &PyArray_CFloatDType;
  }

  // Custom int: every intN fits exactly in either component type.
  if (IsCustomIntDType(other)) {
    Py_INCREF(cls);
    return cls;
  }

  // bfloat16 and half do not contain each other, so use complex64.
  if (IsCustomComplexDType(other)) {
    Py_INCREF(&PyArray_CFloatDType);
    return &PyArray_CFloatDType;
  }

  Py_INCREF(Py_NotImplemented);
  return reinterpret_cast<PyArray_DTypeMeta*>(Py_NotImplemented);
}

template <typename T>
bool RegisterComplexDtype(PyObject* numpy) {
  // On NumPy >= 2.5 (NPY_2_5_API_VERSION == 0x16), complex32 has kind='c',
  // built-in float16 components, and registered real/imag hooks, so it can
  // inherit from np.complexfloating. Older NumPy versions and bcomplex32
  // (kind='V', custom bfloat16 components) remain direct subclasses of
  // np.generic.
  PyTypeObject* base_type =
      (std::is_same_v<T, complex32> && PyArray_RUNTIME_VERSION >= 0x16)
          ? &PyComplexFloatingArrType_Type
          : &PyGenericArrType_Type;
  Safe_PyObjectPtr bases(
      PyTuple_Pack(1, reinterpret_cast<PyObject*>(base_type)));
  PyObject* type =
      PyType_FromSpecWithBases(&CustomComplexType<T>::type_spec, bases.get());
  if (!type) {
    return false;
  }
  CustomComplexType<T>::type_ptr = type;

  Safe_PyObjectPtr module = make_safe(PyUnicode_FromString("ml_dtypes"));
  if (!module) {
    return false;
  }
  if (PyObject_SetAttrString(type, "__module__", module.get()) < 0) {
    return false;
  }

  // Initializes the NumPy descriptor.
  PyArray_ArrFuncs& arr_funcs = CustomComplexType<T>::arr_funcs;
  PyArray_InitArrFuncs(&arr_funcs);
  arr_funcs.getitem = NPyCustomComplex_GetItem<T>;
  arr_funcs.setitem = NPyCustomComplex_SetItem<T>;
  arr_funcs.compare = NPyCustomComplex_Compare<T>;
  arr_funcs.copyswapn = NPyCustomComplex_CopySwapN<T>;
  arr_funcs.copyswap = NPyCustomComplex_CopySwap<T>;
  arr_funcs.nonzero = NPyCustomComplex_NonZero<T>;
  arr_funcs.fill = NPyCustomComplex_Fill<T>;
  arr_funcs.dotfunc = NPyCustomComplex_DotFunc<T>;
  arr_funcs.argmax = NPyCustomComplex_ArgExtremumFunc<T, /*kIsMax=*/true>;
  arr_funcs.argmin = NPyCustomComplex_ArgExtremumFunc<T, /*kIsMax=*/false>;

  PyArray_DescrProto descr_proto = GetCustomComplexDescrProto<T>();
  Py_SET_TYPE(&descr_proto, &PyArrayDescr_Type);
  descr_proto.typeobj = reinterpret_cast<PyTypeObject*>(type);

  static PyArray_DTypeMeta static_dtype_meta = {};
  PyArray_DTypeMeta* dm = InitDTypeMeta(
      &static_dtype_meta, CustomComplexTraits<T>::kQualifiedTypeName,
      &PyArray_ComplexAbstractDType);
  if (!dm) {
    return false;
  }
  CustomComplexType<T>::dtype_meta = dm;

  PyType_Slot dtype_slots[] = {
      {NPY_DT_legacy_descriptor_proto, reinterpret_cast<void*>(&descr_proto)},
      {NPY_DT_getitem,
       reinterpret_cast<void*>(NPyCustomComplex_NewStyleGetItem<T>)},
      {NPY_DT_setitem,
       reinterpret_cast<void*>(NPyCustomComplex_NewStyleSetItem<T>)},
      {NPY_DT_ensure_canonical, reinterpret_cast<void*>(EnsureCanonical)},
      {NPY_DT_default_descr, reinterpret_cast<void*>(DefaultDescr)},
      {NPY_DT_common_dtype,
       reinterpret_cast<void*>(NPyCustomComplex_CommonDType<T>)},
      {0, nullptr}};
  CastSpecList cast_specs = BuildCastSpecs<T>();
  if (InitDTypeFromSlots(dm, reinterpret_cast<PyTypeObject*>(type), dtype_slots,
                         cast_specs.specs()) < 0) {
    return false;
  }
  CustomComplexType<T>::npy_type = dm->type_num;

  // TODO(phawkins): We intentionally leak the pointer to the descriptor.
  // Implement a better module destructor to handle this.
  CustomComplexType<T>::npy_descr =
      PyArray_DescrFromType(CustomComplexType<T>::npy_type);

  if (RegisterRealAndImag<T>(NPY_DTYPE(CustomComplexType<T>::npy_descr)) < 0) {
    return false;
  }

  Safe_PyObjectPtr typeDict_obj =
      make_safe(PyObject_GetAttrString(numpy, "sctypeDict"));
  if (!typeDict_obj) return false;
  // Add the type object to `numpy.typeDict`: that makes
  // `numpy.dtype(type_name)` work.
  if (PyDict_SetItemString(typeDict_obj.get(),
                           CustomComplexTraits<T>::kTypeName,
                           CustomComplexType<T>::type_ptr) < 0) {
    return false;
  }

  // Support dtype(type_name)
  if (PyObject_SetAttrString(
          CustomComplexType<T>::type_ptr, "dtype",
          reinterpret_cast<PyObject*>(CustomComplexType<T>::npy_descr)) < 0) {
    return false;
  }

  return RegisterComplexUFuncs<T>(numpy);
}

}  // namespace

bool RegisterCustomComplex(PyObject* numpy) {
  return RegisterComplexDtype<bcomplex32>(numpy) &&
         RegisterComplexDtype<complex32>(numpy);
}

}  // namespace ml_dtypes
