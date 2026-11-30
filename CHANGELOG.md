# Changelog

All notable changes to `keelcpp/stats` are documented in this file.

## [1.1.0] - 2026-11-30

### Fixed & Improved
- **`lognlike_with_avar` (`src/fit_extra.cpp`)**:
  - Allow non-singular indefinite observed Fisher information matrices (`det < 0` when evaluated far from the MLE) instead of rejecting `det <= 0.0`; only singular or non-finite determinants (`det == 0.0 || !is_finite(det) || !is_finite(1.0 / det)`) return `ErrorCode::Singular`.
- **`cholcov` (`src/mvdist.cpp`)**:
  - Canonicalize row signs of the rank-deficient positive semi-definite factor `T` (`T^T * T = Sigma`) so that the largest-magnitude entry in each row is non-negative, matching deterministic sign conventions across platforms and compilers.
