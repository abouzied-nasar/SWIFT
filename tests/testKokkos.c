/* SPDX-License-Identifier: LGPL-3.0-or-later */
#include "kokkos/swift_kokkos.h"

#include <stdio.h>
#include <stdlib.h>

/* Implemented in testKokkosKernel.cpp. */
int test_kokkos_kernel(void);

int main(void) {
  if (swift_kokkos_initialize() != 0) return EXIT_FAILURE;

  printf("Execution space: %s\n", swift_kokkos_backend());
  const int result = test_kokkos_kernel();
  swift_kokkos_finalize();
  return result == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
