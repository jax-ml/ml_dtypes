/* Copyright 2025 The ml_dtypes Authors.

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

// Shared DType registration and within-dtype casting.

#ifndef ML_DTYPES_DTYPE_COMMON_H_
#define ML_DTYPES_DTYPE_COMMON_H_

#include <Python.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

// clang-format off
#include "ml_dtypes/_src/numpy.h"  // NOLINT (must precede numpy/*)
// clang-format on
#include "ml_dtypes/_src/common.h"

#include "numpy/arrayobject.h"
#include "numpy/dtype_api.h"

namespace ml_dtypes {

// DType metaclass setup.

// NumPy < 2.5 requires explicit tp_repr, tp_str, and tp_new slots (NumPy >= 2.5
// installs legacy_dtype_default_new via NPY_DT_legacy_descriptor_proto).
inline PyObject* DTypeRepr(PyObject* self) {
  return PyArrayDescr_Type.tp_repr(self);
}
inline PyObject* DTypeStr(PyObject* self) {
  return PyArrayDescr_Type.tp_str(self);
}
inline PyObject* DTypeNew(PyTypeObject* subtype, PyObject* args,
                          PyObject* kwds) {
  if (PyTuple_Size(args) != 0 || (kwds != nullptr && PyDict_Size(kwds) != 0)) {
    PyErr_SetString(PyExc_TypeError,
                    "currently only the no-argument instantiation is "
                    "supported; use `np.dtype` instead.");
    return nullptr;
  }
  auto* dm = reinterpret_cast<PyArray_DTypeMeta*>(subtype);
  Py_INCREF(dm->singleton);
  return reinterpret_cast<PyObject*>(dm->singleton);
}

// Initializes a DType class under `base` (e.g. `PyArray_FloatAbstractDType`).
// In NumPy < 2.6, the abstract DTypes are static types and `PyArrayDTypeMeta`
// forbids heap instances (`dtypemeta_traverse` asserts), so we initialize
// `static_dm` via `PyType_Ready`. In NumPy >= 2.6, the abstract DTypes are
// heap types (`Py_TPFLAGS_HEAPTYPE`), so subclasses must also be heap types
// allocated via `PyType_FromMetaclass`.
inline PyArray_DTypeMeta* InitDTypeMeta(PyArray_DTypeMeta* static_dm,
                                        const char* name,
                                        PyArray_DTypeMeta* base) {
  auto* base_tp = reinterpret_cast<PyTypeObject*>(base);
  if (PyType_GetFlags(base_tp) & Py_TPFLAGS_HEAPTYPE) {
#if PY_VERSION_HEX >= 0x030c0000
    PyType_Slot slots[] = {
        {Py_tp_repr, reinterpret_cast<void*>(DTypeRepr)},
        {Py_tp_str, reinterpret_cast<void*>(DTypeStr)},
        {Py_tp_new, reinterpret_cast<void*>(DTypeNew)},
        {0, nullptr},
    };
    PyType_Spec spec = {
        /*.name=*/name,
        /*.basicsize=*/static_cast<int>(sizeof(_PyArray_LegacyDescr)),
        /*.itemsize=*/0,
        /*.flags=*/Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE,
        /*.slots=*/slots,
    };
    return reinterpret_cast<PyArray_DTypeMeta*>(
        PyType_FromMetaclass(&PyArrayDTypeMeta_Type, /*module=*/nullptr, &spec,
                             reinterpret_cast<PyObject*>(base_tp)));
#else
    PyErr_SetString(PyExc_RuntimeError,
                    "Heap-allocated DType base requires Python >= 3.12");
    return nullptr;
#endif
  }
  auto* tp = reinterpret_cast<PyTypeObject*>(static_dm);
  tp->tp_name = name;
  tp->tp_base = base_tp;
  tp->tp_flags = Py_TPFLAGS_DEFAULT;
  tp->tp_basicsize = sizeof(_PyArray_LegacyDescr);
  tp->tp_repr = DTypeRepr;
  tp->tp_str = DTypeStr;
  tp->tp_new = DTypeNew;
  if (PyType_Ready(tp) < 0) {
    return nullptr;
  }
  return static_dm;
}

// Native descriptors retain their metadata; swapped descriptors normalize
// to the singleton, discarding metadata.
inline PyArray_Descr* EnsureCanonical(PyArray_Descr* self) {
  if (PyDataType_ISNOTSWAPPED(self)) {
    Py_INCREF(self);
    return self;
  }
  PyArray_Descr* singleton = NPY_DTYPE(self)->singleton;
  Py_INCREF(singleton);
  return singleton;
}

// Returns the singleton descriptor; the inherited constructor fails on NumPy
// < 2.5.
inline PyArray_Descr* DefaultDescr(PyArray_DTypeMeta* cls) {
  Py_INCREF(cls->singleton);
  return cls->singleton;
}

// Within-dtype casts.

template <typename Bits>
struct FillContiguousKernel {
  template <int kVecBytes, bool kScalable>
  ML_DTYPES_ALWAYS_INLINE static int Run(PyArrayMethod_Context* /*context*/,
                                         char* const data[],
                                         const npy_intp dimensions[],
                                         const npy_intp* /*strides*/,
                                         NpyAuxData* /*auxdata*/) {
    const npy_intp n = dimensions[0];
    if (n <= 0) {
      return 0;
    }
    char* dst = data[1];
    Bits bits;
    std::memcpy(&bits, data[0], sizeof(bits));
    if (bits == 0 && n >= 64) {
      std::memset(dst, 0, static_cast<size_t>(n) * sizeof(bits));
      return 0;
    }
    constexpr int kWidth = kVecBytes / sizeof(Bits);
    if constexpr (kWidth == 0) {
      for (npy_intp i = 0; i < n; ++i) {
        std::memcpy(dst + i * sizeof(Bits), &bits, sizeof(Bits));
      }
    } else if constexpr (kScalable) {
      ML_DTYPES_VECTORIZE_WIDTH_SCALABLE(kWidth)
      for (npy_intp i = 0; i < n; ++i) {
        std::memcpy(dst + i * sizeof(Bits), &bits, sizeof(Bits));
      }
    } else {
      ML_DTYPES_VECTORIZE_WIDTH(kWidth)
      for (npy_intp i = 0; i < n; ++i) {
        std::memcpy(dst + i * sizeof(Bits), &bits, sizeof(Bits));
      }
    }
    return 0;
  }
};

template <typename Bits>
inline PyArrayMethod_StridedLoop* SelectFillContiguousLoop() {
  return SelectSimdFn<FillContiguousKernel<Bits>, PyArrayMethod_StridedLoop>();
}

inline int ContiguousFillByteMethodLoop(PyArrayMethod_Context* /*context*/,
                                        char* const data[],
                                        const npy_intp dimensions[],
                                        const npy_intp* /*strides*/,
                                        NpyAuxData* /*auxdata*/) {
  const npy_intp n = dimensions[0];
  if (n <= 0) {
    return 0;
  }
  const unsigned char byte = static_cast<unsigned char>(data[0][0]);
  if (n == 1) {
    data[1][0] = static_cast<char>(byte);
  } else {
    std::memset(data[1], byte, static_cast<size_t>(n));
  }
  return 0;
}

template <typename Bits>
inline int ContiguousCopyMethodLoop(PyArrayMethod_Context* /*context*/,
                                    char* const data[],
                                    const npy_intp dimensions[],
                                    const npy_intp* /*strides*/,
                                    NpyAuxData* /*auxdata*/) {
  const npy_intp n = dimensions[0];
  if (n <= 0) {
    return 0;
  }
  if (n == 1) {
    Bits v;
    std::memcpy(&v, data[0], sizeof(v));
    std::memcpy(data[1], &v, sizeof(v));
  } else {
    std::memmove(data[1], data[0], static_cast<size_t>(n) * sizeof(Bits));
  }
  return 0;
}

template <typename Bits>
inline int StridedFillMethodLoop(PyArrayMethod_Context* /*context*/,
                                 char* const data[],
                                 const npy_intp dimensions[],
                                 const npy_intp strides[],
                                 NpyAuxData* /*auxdata*/) {
  const npy_intp n = dimensions[0];
  if (n <= 0) {
    return 0;
  }
  Bits bits;
  std::memcpy(&bits, data[0], sizeof(bits));
  char* dst = data[1];
  const npy_intp dstride = strides[1];
  for (npy_intp i = 0; i < n; ++i) {
    std::memcpy(dst + dstride * i, &bits, sizeof(bits));
  }
  return 0;
}

template <typename Bits>
inline int StridedCopyMethodLoop(PyArrayMethod_Context* /*context*/,
                                 char* const data[],
                                 const npy_intp dimensions[],
                                 const npy_intp strides[],
                                 NpyAuxData* /*auxdata*/) {
  const npy_intp n = dimensions[0];
  const char* src = data[0];
  char* dst = data[1];
  const npy_intp sstride = strides[0];
  const npy_intp dstride = strides[1];
  for (npy_intp i = 0; i < n; ++i) {
    Bits v;
    std::memcpy(&v, src + sstride * i, sizeof(v));
    std::memcpy(dst + dstride * i, &v, sizeof(v));
  }
  return 0;
}

// Fills `n` elements at `dst` (with byte stride `dstride`) from the single
// element at `src`. Uses `memset` for 1-byte types and all-zero bit patterns
// (preserving `-0.0`), runtime-dispatched SIMD loops for contiguous 2/4-byte
// fills, and hoists the scalar load out of strided loops.
template <typename T>
inline void FillStrided(char* dst, npy_intp dstride, const char* src,
                        npy_intp n) {
  static_assert(sizeof(T) == 1 || sizeof(T) == 2 || sizeof(T) == 4,
                "Unsupported element size");
  if (n <= 0) {
    return;
  }
  using Bits = std::conditional_t<
      sizeof(T) == 1, uint8_t,
      std::conditional_t<sizeof(T) == 2, uint16_t, uint32_t>>;
  if (dstride == sizeof(T)) {
    if constexpr (sizeof(T) == 1) {
      std::memset(dst, static_cast<unsigned char>(*src),
                  static_cast<size_t>(n));
    } else {
      char* args[2] = {const_cast<char*>(src), dst};
      SelectFillContiguousLoop<Bits>()(nullptr, args, &n, nullptr, nullptr);
    }
    return;
  }
  Bits bits;
  std::memcpy(&bits, src, sizeof(bits));
  for (npy_intp i = 0; i < n; ++i) {
    std::memcpy(dst + dstride * i, &bits, sizeof(bits));
  }
}

// Copies values using the legacy copy/swap loop.
inline int WithinDTypeCastLoop(PyArrayMethod_Context* context,
                               char* const data[], const npy_intp dimensions[],
                               const npy_intp strides[],
                               NpyAuxData* /*auxdata*/) {
  const bool swap = PyDataType_ISNOTSWAPPED(context->descriptors[0]) !=
                    PyDataType_ISNOTSWAPPED(context->descriptors[1]);
  PyArray_ArrFuncs* funcs = PyDataType_GetArrFuncs(context->descriptors[0]);
  funcs->copyswapn(data[1], strides[1], data[0], strides[0], dimensions[0],
                   swap, nullptr);
  return 0;
}

template <typename Bits>
inline PyArrayMethod_StridedLoop* SelectWithinDTypeLoop(
    const npy_intp* strides) {
  constexpr npy_intp kSize = static_cast<npy_intp>(sizeof(Bits));
  if (strides[1] == kSize) {
    if (strides[0] == kSize) {
      return &ContiguousCopyMethodLoop<Bits>;
    }
    if (strides[0] == 0) {
      if constexpr (sizeof(Bits) == 1) {
        return &ContiguousFillByteMethodLoop;
      } else {
        return SelectFillContiguousLoop<Bits>();
      }
    }
  }
  if (strides[0] == 0) {
    return &StridedFillMethodLoop<Bits>;
  }
  if (strides[0] != NPY_MAX_INTP && strides[1] != NPY_MAX_INTP) {
    return &StridedCopyMethodLoop<Bits>;
  }
  return &WithinDTypeCastLoop;
}

// Selects a specialized within-dtype loop once per array operation, avoiding
// per-chunk swap checks, `copyswapn` indirection, and SIMD target dispatch.
inline int WithinDTypeGetLoop(PyArrayMethod_Context* context, int /*aligned*/,
                              int /*move_references*/, const npy_intp* strides,
                              PyArrayMethod_StridedLoop** out_loop,
                              NpyAuxData** out_transferdata,
                              NPY_ARRAYMETHOD_FLAGS* flags) {
  *out_transferdata = nullptr;
  *flags = NPY_METH_NO_FLOATINGPOINT_ERRORS;
  const bool swap = PyDataType_ISNOTSWAPPED(context->descriptors[0]) !=
                    PyDataType_ISNOTSWAPPED(context->descriptors[1]);
  if (!swap) {
    switch (context->descriptors[0]->elsize) {
      case 1:
        *out_loop = SelectWithinDTypeLoop<uint8_t>(strides);
        return 0;
      case 2:
        *out_loop = SelectWithinDTypeLoop<uint16_t>(strides);
        return 0;
      case 4:
        *out_loop = SelectWithinDTypeLoop<uint32_t>(strides);
        return 0;
      default:
        break;
    }
  }
  *out_loop = &WithinDTypeCastLoop;
  return 0;
}

// Resolves descriptors without normalizing byte order; matching orders allow a
// view.
static NPY_CASTING WithinDTypeCastResolve(
    struct PyArrayMethodObject_tag* /*method*/,
    PyArray_DTypeMeta* const* dtypes, PyArray_Descr* const* given_descrs,
    PyArray_Descr** loop_descrs, npy_intp* view_offset) {
  Py_INCREF(given_descrs[0]);
  loop_descrs[0] = given_descrs[0];
  if (given_descrs[1] != nullptr) {
    Py_INCREF(given_descrs[1]);
    loop_descrs[1] = given_descrs[1];
  } else {
    Py_INCREF(dtypes[1]->singleton);
    loop_descrs[1] = dtypes[1]->singleton;
  }
  if (PyDataType_ISNOTSWAPPED(loop_descrs[0]) ==
      PyDataType_ISNOTSWAPPED(loop_descrs[1])) {
    *view_offset = 0;
    return NPY_NO_CASTING;
  }
  return NPY_EQUIV_CASTING;
}

// DType registration.

// Registers a fixed-size DType with its self-cast and cross-dtype ArrayMethods.
inline int InitDTypeFromSlots(
    PyArray_DTypeMeta* dm, PyTypeObject* scalar_type, PyType_Slot* slots,
    const std::vector<PyArrayMethod_Spec*>& cross_casts = {}) {
  PyArray_DTypeMeta* self_cast_dtypes[2] = {nullptr, nullptr};
  PyType_Slot self_cast_slots[] = {
      {NPY_METH_resolve_descriptors,
       reinterpret_cast<void*>(WithinDTypeCastResolve)},
      {NPY_METH_get_loop, reinterpret_cast<void*>(WithinDTypeGetLoop)},
      {0, nullptr}};
  PyArrayMethod_Spec self_cast_spec;
  self_cast_spec.name = "within_dtype_cast";
  self_cast_spec.nin = 1;
  self_cast_spec.nout = 1;
  // Byte swaps need equiv casting; the resolver permits views when possible.
  self_cast_spec.casting = NPY_EQUIV_CASTING;
  self_cast_spec.flags = static_cast<NPY_ARRAYMETHOD_FLAGS>(
      NPY_METH_SUPPORTS_UNALIGNED | NPY_METH_NO_FLOATINGPOINT_ERRORS);
  self_cast_spec.dtypes = self_cast_dtypes;
  self_cast_spec.slots = self_cast_slots;

  std::vector<PyArrayMethod_Spec*> casts;
  casts.reserve(cross_casts.size() + 2);
  casts.push_back(&self_cast_spec);
  casts.insert(casts.end(), cross_casts.begin(), cross_casts.end());
  casts.push_back(nullptr);

  PyArrayDTypeMeta_Spec dtype_spec;
  dtype_spec.typeobj = scalar_type;
  dtype_spec.flags = NPY_DT_NUMERIC;
  dtype_spec.casts = casts.data();
  dtype_spec.slots = slots;
  dtype_spec.baseclass = nullptr;

  return PyArrayInitDTypeMeta_FromSpec(dm, &dtype_spec);
}

}  // namespace ml_dtypes

#endif  // ML_DTYPES_DTYPE_COMMON_H_
