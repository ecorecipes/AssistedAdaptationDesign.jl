# User Guide

This guide summarises the mathematical formulations implemented in `AssistedAdaptationDesign.jl` and how each subsystem composes with sibling `ecorecipes` packages.

## 1. Multi-Trait Selection, Bulmer Erosion, and ``G \times E`` Transfer

Let ``\mathbf{G}_0`` be the equilibrium additive genetic covariance matrix, ``\mathbf{P}_0`` the strictly positive-definite phenotypic covariance matrix, and ``\mathbf{E} = \mathbf{P}_0 - \mathbf{G}_0 \succeq 0`` the constant environmental covariance matrix. Under truncation selection on linear index ``I = \mathbf{b}^\top \mathbf{z}`` with selected proportion ``p \in (0, 1)``, threshold ``x_p = \Phi^{-1}(1 - p)``, selection intensity ``i = \phi(x_p) / p``, and variance-reduction factor ``k = i(i - x_p)``:

```math
\Delta \bar{\mathbf{z}}_t = \mathbf{G}_t \mathbf{P}_t^{-1} \mathbf{S}_t, \qquad
\mathbf{S}_t = \frac{i}{\sqrt{\mathbf{b}^\top \mathbf{P}_t \mathbf{b}}} \mathbf{P}_t \mathbf{b}.
```

Gametic-phase disequilibrium ``\mathbf{D}_t`` and genic covariance ``\mathbf{G}_{\text{genic},t}`` evolve jointly with finite-``N_e`` drift retention ``\rho = 1 - 1 / (\text{ploidy} \cdot N_e)`` via

```math
\mathbf{G}_{\text{genic}, t+1} = \rho \mathbf{G}_{\text{genic}, t}, \qquad
\mathbf{D}_{t+1} = \rho \left(\frac{1}{2}\mathbf{D}_t - \frac{1}{2} k \frac{(\mathbf{G}_t \mathbf{b})(\mathbf{G}_t \mathbf{b})^\top}{\mathbf{b}^\top \mathbf{P}_t \mathbf{b}}\right), \qquad
\mathbf{G}_{t+1} = \mathbf{G}_{\text{genic}, t+1} + \mathbf{D}_{t+1}.
```

To eliminate antagonistic correlated responses on protected traits ``\mathbf{C}^\top \mathbf{G} \mathbf{b} = \mathbf{0}``, [`smith_hazel_index`](@ref) applies the exact Kempthorne & Nordskog (1959) projection with ``\mathbf{M} = \mathbf{G}\mathbf{C}``:

```math
\mathbf{b}^* = \left[\mathbf{I} - \mathbf{P}^{-1} \mathbf{M} (\mathbf{M}^\top \mathbf{P}^{-1} \mathbf{M})^{-1} \mathbf{M}^\top\right] \mathbf{P}^{-1} \mathbf{G} \mathbf{a}.
```

Captive-to-wild transfer applies Falconer (1952) via [`gxe_correlated_response`](@ref):

```math
R_{\text{wild}} = r_G \sqrt{\frac{h^2_{\text{wild}}}{h^2_{\text{lab}}}} \frac{\sigma_{P,\text{wild}}}{\sigma_{P,\text{lab}}} R_{\text{lab}}.
```

## 2. Outbreeding Depression and Hybrid Breakdown

[`LynchEpistasisModel`](@ref) implements the six-parameter joint additive–dominance–epistasis line-cross model (`z0, a, d, aa, ad, dd`) under both the ``F_\infty`` metric (with exact two-locus linkage recombination rate ``c \in [0, 0.5]`` and exact 5-state selfing Markov transitions) and Lynch's (1991) ``F_2``-centred metric (`metric = :F2`). [`fit_lynch_epistasis`](@ref) performs weighted least-squares joint-scaling tests against the additive–dominance null model.

[`DMIModel`](@ref) implements Orr's (1995) quadratic snowball ``I(K) = \frac{1}{2} p_{\text{DMI}} K(K - 1)``, Turelli & Orr's (2000) incompatible-genotype frequencies ``(p_0, p_1, p_2)`` and breakdown scores ``S = n_{\text{DMI}}(p_0 h_0 + p_1 h_1 + p_2 h_2)``, and [`simulate_hybrid_breakdown`](@ref) tracks exact deterministic four-gamete recombination and viability-selection purging across generations.

## 3. Assisted Gene Flow and Split-Population Ryman–Laikre Refuges

[`AssistedGeneFlowModel`](@ref) couples per-generation donor migration (`migration_rate`, `donor_mismatch`), Gaussian stabilising selection (`omega2`), climate velocity (`v_climate`), between-population migration variance inflation ``m(1 - m)(z_{d,t} - \bar{z}_t)^2``, optional outbreeding penalty, and finite-``N_e`` drift. [`critical_migration_bounds`](@ref) solves for the exact quasi-stationary safe migration window ``[m_{\min}, m_{\max}]`` and optimal rate ``m_{\text{opt}}``.

[`optimal_broodstock_split`](@ref) partitions a wild population of effective size ``N_{e,w}`` into an unstocked refuge fraction ``r`` and a stocked compartment fraction ``1 - r`` supplemented at captive fraction ``x`` from a broodstock of size ``N_{e,c}``. Calling `EffectivePopulationSize.ryman_laikre_ne(x, ne_captive, (1 - r) * ne_wild)` on the stocked compartment yields the combined effective size

```math
\frac{1}{N_{e,\text{combined}}(x, r)} = \frac{r + (1 - r)(1 - x)^2}{N_{e,w}} + \frac{(1 - r)^2 x^2}{N_{e,c}},
```

which is constrained by ``N_{e,\text{combined}} / N_{e,w} \ge \text{min\_ne\_ratio}``.

## 4. Heritability Estimation, Power, and Phenotyping VOI

[`estimate_heritability`](@ref) provides:

1. **`:parent_offspring`**: midparent and single-parent OLS regression with exact Student-``t`` intervals.
2. **`:half_sib`**: balanced and unbalanced one-way paternal half-sib ANOVA (Swiger et al. 1964 SE) and nested sire/dam ANOVA separating ``V_A``, ``V_D``, and ``V_E`` (Becker 1984 / Satterthwaite SE).
3. **`:animal_model`**: exact spectral Profile REML (Patterson & Thompson 1971; Kang et al. 2008) over ``\mathbf{A} = 2\mathbf{K}`` from `EffectivePopulationSize.pedigree_kinship` (or a supplied genomic relationship matrix), returning exact REML log-likelihood, expected Fisher-information delta-method SE of ``\hat{h}^2``, and Henderson BLUP breeding values for all phenotyped and unphenotyped pedigree individuals.

[`phenotyping_study_power`](@ref) calculates exact finite-sample ``F``- and ``t``-distribution detection power and standard errors, while loading `DecisionAnalysis.jl` unlocks [`phenotyping_study`](@ref) and [`phenotyping_enbs_curve`](@ref) for direct EVSI and ENBS sample-size optimisation.

## 5. Cross-Language Parity Verification

`validation/parity_genetics_r_py.jl` live-validates `AssistedAdaptationDesign.jl` against CRAN R (`nadiv::makeA`, `lme4::lmer`, `nlme::lme`, `stats::lm`) and Python (`scipy.optimize`, `scipy.stats`, `statsmodels.OLS`), confirming machine-precision parity on pedigree matrices and OLS (`< 1e-15`) and `< 2e-7` agreement on REML mixed and animal models.
