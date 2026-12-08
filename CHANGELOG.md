# Changelog

All notable changes to `AssistedAdaptationDesign.jl` are documented in this file.

## [0.1.1] - 2026-12-08

### Added
- **Exact 1D Gauss–Legendre quadrature for finite-sample heritability power and moments:**
  - `phenotyping_study_power` now computes deterministic exact finite-sample power, mean,
    standard error, and MSE (`finite_sample_power`, `finite_sample_mean_h2`,
    `finite_sample_se`, `finite_sample_mse`) by default (`method = :quadrature`,
    `n_quad = 64`), with optional practical detection threshold `h2_min >= 0` and clamping
    control `clamp_h2 = true`:
    - **One-way half-sib & full-sib ANOVA:** closed-form joint detection power
      `P(F > F_alpha ∩ h2_hat(F) >= h2_min)` and piecewise-smooth 1D Gauss–Legendre
      quadrature on the exact pivotal `F_{S-1, S(n-1)}` quantile transform (`< 1e-10`
      accuracy, zero Monte Carlo variance).
    - **Nested sire/dam half-sib ANOVA (`dams_per_sire > 1`):** exact Lukacs–Beta 2D
      quadrature over independent Beta variance ratios.
    - **Parent–offspring midparent regression:** exact closed-form censored Gaussian
      moments and conditional noncentral-`t` power integrated over the 1D random design
      sum of squares `S_xx ~ (1/2) * Chisq(S - 1)` to `< 1e-10` accuracy.
  - Preserves full backward compatibility with `n_mc > 0`, `method = :asymptotic`,
    `method = :mc`, and the 14-argument `PhenotypingPowerResult` constructor.

## [0.1.0] - 2026-12-04

- Initial release: multi-trait selective breeding (Smith–Hazel / Kempthorne–Nordskog,
  Bulmer erosion, `G × E` transfer), outbreeding depression (Lynch epistasis, Orr /
  Turelli–Orr DMI), assisted gene flow with Ryman–Laikre split-population refuges,
  heritability estimation (OLS, ANOVA, spectral Profile REML animal model), and
  phenotyping study power & EVSI/ENBS extensions.
