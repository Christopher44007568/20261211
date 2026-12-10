#include <cstdint>
#include <cmath>

// Fused 2x2 block preconditioner update.
//
// packed contains three doubles per block: [a, off, c] for
// A = [[a, off], [off, c]].  The block layout uses two consecutive parameter
// and gradient coordinates per block.  A completely zero block uses the
// identity preconditioner, which is the explicit zero-block policy used by
// the Python reference and acceptance checks.
//
// The kernel never caches an inverse.  Every call derives the direction from
// the packed matrix currently supplied by the caller.
extern "C" int block_update_2x2(
    const double* packed,
    const double* gradient,
    double* parameter,
    double alpha,
    int block_count,
    double* direction) {
  if (packed == nullptr || gradient == nullptr || parameter == nullptr || block_count < 0) {
    return 1;
  }

  for (int block = 0; block < block_count; ++block) {
    const double a = packed[3 * block];
    const double off = packed[3 * block + 1];
    const double c = packed[3 * block + 2];
    const double g0 = gradient[2 * block];
    const double g1 = gradient[2 * block + 1];

    double d0;
    double d1;

    if (a == 0.0 && off == 0.0 && c == 0.0) {
      d0 = -g0;
      d1 = -g1;
    } else {
      const double determinant = a * c - off * off;
      if (!(determinant > 0.0) || !std::isfinite(determinant)) {
        return 2 + block;
      }
      const double inverse_determinant = 1.0 / determinant;
      d0 = -(c * g0 - off * g1) * inverse_determinant;
      d1 = -(-off * g0 + a * g1) * inverse_determinant;
    }

    if (direction != nullptr) {
      direction[2 * block] = d0;
      direction[2 * block + 1] = d1;
    }
    parameter[2 * block] += alpha * d0;
    parameter[2 * block + 1] += alpha * d1;
  }

  return 0;
}
