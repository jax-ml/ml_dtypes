/* Copyright 2026 The ml_dtypes Authors. All Rights Reserved.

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

// Standalone C++17 regression tests for complex32/bcomplex32 conversions:
// std::complex<double> construction (ambiguous with an implicit operator
// bool), carrier-to-carrier component conversion, and the explicit operator
// bool() contract. Run by the `cpp-test` job.

#include "ml_dtypes/include/complex_types.h"

#include <complex>
#include <cstdio>
#include <type_traits>

namespace {

using c32 = ml_dtypes::complex32;
using bc32 = ml_dtypes::bcomplex32;

static_assert(!std::is_convertible_v<c32, bool>,
              "complex32 operator bool must be explicit");
static_assert(!std::is_convertible_v<bc32, bool>,
              "bcomplex32 operator bool must be explicit");

template <typename T>
bool CheckComponents(const char* label, const T& value, float real,
                     float imag) {
  const float actual_real = static_cast<float>(value.real());
  const float actual_imag = static_cast<float>(value.imag());
  if (actual_real == real && actual_imag == imag) return true;
  std::fprintf(stderr, "%s: expected (%g, %g), got (%g, %g)\n", label, real,
               imag, actual_real, actual_imag);
  return false;
}

template <typename From, typename To>
bool CheckConversions(const char* label) {
  return CheckComponents(label, static_cast<To>(From(3.0f, 4.0f)), 3.0f, 4.0f);
}

}  // namespace

int main() {
  bool ok = true;
  ok &= CheckConversions<c32, bc32>("c32->bc32");
  ok &= CheckConversions<bc32, c32>("bc32->c32");
  ok &= CheckConversions<c32, std::complex<double>>("c32->complex<double>");
  ok &= CheckConversions<bc32, std::complex<double>>("bc32->complex<double>");
  if (!ok) return 1;
  std::printf("OK: complex32/bcomplex32 conversions\n");
  return 0;
}
