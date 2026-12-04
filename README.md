# AssistedAdaptationDesign.jl

[![CI](https://github.com/ecorecipes/AssistedAdaptationDesign.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/ecorecipes/AssistedAdaptationDesign.jl/actions/workflows/CI.yml)
[![Docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://ecorecipes.github.io/AssistedAdaptationDesign.jl/dev/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Pure-MIT, Catlab-free Julia 1.13 package for quantitative-genetic assisted adaptation, multi-trait selective breeding under Bulmer variance erosion and $G \times E$, outbreeding-depression screening, assisted gene flow with Ryman–Laikre refuge allocation, and heritability estimation & phenotyping value-of-information (VOI) design.

## Features

- **Multi-trait selection, Bulmer erosion, and $G \times E$ (`src/selection_design.jl`)**:
  - `SelectionProgramme`, `SelectionTrajectory`, `simulate_selection_response` with multivariate breeder's equation (reusing `EffectivePopulationSize.lande_response`), exact multivariate Bulmer (1971) gametic-phase disequilibrium recursion, finite-$N_e$ genetic drift erosion, genomic prediction transfer (`EffectivePopulationSize.gp_transfer_accuracy`), Falconer (1952) captive-to-wild correlated response (`gxe_correlated_response`), and pleiotropic load tracking.
  - `smith_hazel_index` supporting both unconstrained Smith–Hazel and exact Kempthorne–Nordskog restricted selection indices.
  - `truncation_selection_intensity` and exact closed-form `bulmer_equilibrium_variance`.
- **Outbreeding depression & hybrid breakdown (`src/outbreeding.jl`)**:
  - `LynchEpistasisModel`, `lynch_coefficients`, `hybrid_generation_mean`, and `fit_lynch_epistasis` (Lynch 1991 / Mather & Jinks 1982) across `:P1`, `:P2`, `:F1`, `:F2`, `:BC1`, `:BC2`, `:F3`, and `:Fn` with exact linkage recombination and joint-scaling $\chi^2$ tests.
  - `DMIModel`, `dmi_breakdown_score`, `dmi_generation_fitness`, and `simulate_hybrid_breakdown` (Orr 1995 snowball; Turelli & Orr 2000 breakdown scores and exact deterministic two-locus purging).
- **Assisted gene flow & Ryman–Laikre wild refuges (`src/gene_flow.jl`)**:
  - `AssistedGeneFlowModel`, `simulate_agf`, and `critical_migration_bounds` quantifying exact safe migration windows $[m_{\min}, m_{\max}]$ separating climate-lag extinction from local-adaptation swamping and outbreeding load.
  - `optimal_broodstock_split` jointly optimising captive stocking fraction $x$ and unstocked wild split-refuge fraction $r_{\text{refuge}}$ via `EffectivePopulationSize.ryman_laikre_ne`.
- **Heritability estimation & phenotyping study power (`src/heritability_studies.jl`)**:
  - `estimate_heritability` for `:parent_offspring` OLS, one-way & nested sire/dam `:half_sib` ANOVA (Swiger/Satterthwaite SE), and exact spectral Profile REML `:animal_model` using `EffectivePopulationSize.pedigree_kinship` (with fixed effects, missing phenotypes, Fisher-information SE, and Henderson BLUP breeding values).
  - `phenotyping_study_power` for exact finite-sample $F$-/$t$-distribution statistical power and optional Monte Carlo verification.
- **Weak-dependency ecosystem extensions (`ext/`)**:
  - `DecisionAnalysis`: `PhenotypingStudy <: DecisionAnalysis.AbstractStudyDesign` (`phenotyping_study`) with exact minimal sufficient-statistic simulation & likelihood, plus `phenotyping_enbs_curve`.
  - `PopulationViability`: `agf_to_genetic_rescue_spec` coupling AGF and DMI/Lynch outbreeding penalties into `PopulationViability.GeneticRescueSpec`.
  - `ModelProvenance`: `heritability_to_literature_parameter` tagging `:empirical`, `:proxy_taxon`, and `:knowledge_gap` provenance.
  - `ResilienceCore`: `breeding_derivation_event` emitting immutable `DerivationEvent` audit records.

## Live Cross-Language Parity

`validation/parity_genetics_r_py.jl` cross-validates `AssistedAdaptationDesign.jl` live against CRAN R (`nadiv`, `lme4`, `nlme`, `stats`) and Python (`scipy`, `statsmodels`, `numpy`):

| Check | Reference | Max \|diff\| | Tolerance |
|:--|:--|--:|--:|
| Pedigree relationship matrix $A$ | R `nadiv::makeA` | `1.11e-16` | `1.0e-12` |
| Parent–offspring $\hat{h}^2$, SE, 95% CI | R `stats::lm` | `2.22e-16` | `1.0e-11` |
| Parent–offspring $\hat{h}^2$, SE, 95% CI | Python `statsmodels.OLS` | `4.44e-16` | `1.0e-11` |
| Balanced half-sib $V_A, V_P, h^2$ | R `lme4::lmer` (REML) | `4.18e-8` | `1.0e-5` |
| Balanced half-sib $V_A, V_P, h^2$ | R `nlme::lme` (REML) | `1.72e-7` | `1.0e-5` |
| Nested sire/dam $V_A, V_D, V_P, h^2$ | R `lme4::lmer` (REML) | `1.36e-8` | `1.0e-5` |
| Animal-model REML ($V_A, V_P, h^2, \ell_{\text{REML}}$) | R `lme4::lmer` (REML) | `4.15e-8` | `1.0e-6` |
| Inbred animal-model REML ($h^2, V_A, V_E, \ell, \text{SE}, \text{BLUP}$) | Python `scipy` Cholesky | `7.35e-9` | `1.0e-6` |
| Truncation, Bulmer equilibrium & $F$-test power | Python `scipy.stats` | `1.33e-15` | `1.0e-11` |
| Kempthorne–Nordskog & Lynch (1991) identities | Python `numpy` | `0.0` | `1.0e-12` |

## Vignettes

Three executed Quarto tutorials live under `vignettes/` (and are synced into `docs/src/tutorials/` via `scripts/sync_vignettes.jl`):

1. `vignettes/01_multitrait_selection_gxe_and_bulmer/` — Multi-trait selective breeding, Bulmer erosion, Kempthorne–Nordskog restricted indices, $G \times E$, and genomic transfer.
2. `vignettes/02_outbreeding_depression_and_agf_refuges/` — Lynch (1991) epistasis, Orr/Turelli–Orr DMI purging, safe AGF migration windows, Ryman–Laikre wild refuges, and `PopulationViability.jl` coupling.
3. `vignettes/03_heritability_estimation_and_phenotyping_voi/` — Parent–offspring, nested half-sib, and REML animal-model heritability estimation, trial power, `ModelProvenance.jl` grading, and `DecisionAnalysis.jl` EVSI/ENBS phenotyping trial sizing.

## Licence

MIT License. Copyright (c) 2026 Simon Frost.
