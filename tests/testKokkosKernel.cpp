/* SPDX-License-Identifier: LGPL-3.0-or-later */
#include <Kokkos_Core.hpp>
#include <cstdio>
#include <exception>
#include <iostream>

extern "C" int test_kokkos_kernel(void) {
  if (!Kokkos::is_initialized() || Kokkos::is_finalized()) {
    std::fprintf(stderr, "Initialize Kokkos before running the check.\n");
    return 1;
  }
  try {
    constexpr int count = 4096;
    Kokkos::View<double *> values("swift_build_check", count);
    Kokkos::parallel_for(
        "swift_build_check_fill", count,
        KOKKOS_LAMBDA(const int i) { values(i) = 2.0 * i + 1.0; });
    double sum = 0.0;
    Kokkos::parallel_reduce(
        "swift_build_check_reduce", count,
        KOKKOS_LAMBDA(const int i, double &partial) { partial += values(i); },
        sum);
    Kokkos::fence();
    auto host =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), values);
    for (int i = 0; i < count; ++i) {
      if (host(i) != 2.0 * i + 1.0) {
        std::fprintf(stderr, "Kokkos check failed at element %d.\n", i);
        return 1;
      }
    }
    const double expected = static_cast<double>(count) * count;
    Kokkos::print_configuration(std::cout, true);
    std::printf("Checksum: %.0f; expected: %.0f\n", sum, expected);
    if (sum != expected) return 1;
    std::puts(
        "PASS: SWIFT C entry point -> Kokkos kernel -> host verification");
    return 0;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "Kokkos check failed: %s\n", error.what());
    return 1;
  } catch (...) {
    std::fprintf(stderr, "Kokkos check failed.\n");
    return 1;
  }
}
