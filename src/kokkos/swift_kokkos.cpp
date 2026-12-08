/* SPDX-License-Identifier: LGPL-3.0-or-later */
#include "swift_kokkos.h"

#include <Kokkos_Core.hpp>
#include <cstdio>
#include <cstdlib>
#include <exception>

namespace {
bool owns_runtime = false;
}

extern "C" int swift_kokkos_initialize(void) {
  try {
    if (Kokkos::is_finalized()) {
      std::fprintf(stderr,
                   "Kokkos cannot be initialized after finalization.\n");
      return 1;
    }
    if (!Kokkos::is_initialized()) {
      Kokkos::initialize();
      owns_runtime = true;
    }
    return 0;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "Kokkos initialization failed: %s\n", error.what());
    return 1;
  } catch (...) {
    std::fprintf(stderr, "Kokkos initialization failed.\n");
    return 1;
  }
}

extern "C" void swift_kokkos_finalize(void) {
  try {
    if (owns_runtime && Kokkos::is_initialized() && !Kokkos::is_finalized()) {
      Kokkos::finalize();
      owns_runtime = false;
    }
  } catch (...) {
    /* Never propagate a C++ exception through the C interface/atexit. */
    std::fprintf(stderr, "Kokkos finalization failed.\n");
    std::abort();
  }
}

extern "C" const char *swift_kokkos_backend(void) {
  return Kokkos::DefaultExecutionSpace::name();
}
