# AssistedAdaptationDesign.jl

*Quantitative-genetic breeding, outbreeding-depression screening, assisted gene flow with Ryman–Laikre refuge allocation, and heritability phenotyping value-of-information design in Julia 1.13.*

`AssistedAdaptationDesign.jl` is a pure-MIT, Catlab-free Julia package for the `ecorecipes` ecological modelling ecosystem. It builds directly on `EffectivePopulationSize.jl` and `EcologicalInterfaces.jl` (with zero export clashes) to provide decision-ready quantitative-genetic models for conservation breeding, climate-adaptation translocation, and empirical phenotyping trial design.

## Core Capabilities

- **Multi-trait selective breeding, Bulmer erosion, and ``G \times E`` transfer**
  - [`SelectionProgramme`](@ref) and [`simulate_selection_response`](@ref): multivariate breeder's equation coupled with exact multivariate Bulmer (1971) / Tallis (1987) gametic-phase disequilibrium recursion, finite-``N_e`` genetic drift erosion, genomic-prediction cross-population transfer (`EffectivePopulationSize.gp_transfer_accuracy`), Falconer (1952) captive-to-wild correlated response ([`gxe_correlated_response`](@ref)), and pleiotropic load tracking.
  - [`smith_hazel_index`](@ref): optimal Smith–Hazel selection indices and exact Kempthorne–Nordskog restricted selection indices eliminating correlated erosion on non-target fitness traits.
  - [`truncation_selection_intensity`](@ref) and [`bulmer_equilibrium_variance`](@ref): exact Gaussian truncation intensities, variance-reduction factors ``k = i(i - x_p)``, and closed-form Bulmer equilibrium variances.
- **Outbreeding depression and hybrid breakdown**
  - [`LynchEpistasisModel`](@ref), [`lynch_coefficients`](@ref), [`hybrid_generation_mean`](@ref), and [`fit_lynch_epistasis`](@ref): exact Mather–Jinks / Lynch (1991) additive–dominance–epistasis line-cross models contrasting ``F_1`` heterosis against ``F_2``/backcross/``F_3`` breakdown, with exact linkage recombination and weighted least-squares joint-scaling tests.
  - [`DMIModel`](@ref), [`dmi_breakdown_score`](@ref), [`dmi_generation_fitness`](@ref), and [`simulate_hybrid_breakdown`](@ref): Orr (1995) quadratic snowball, Turelli–Orr (2000) generation breakdown scores, and deterministic multi-generation two-locus incompatibility purging.
- **Assisted gene flow (AGF) and Ryman–Laikre wild refuges**
  - [`AssistedGeneFlowModel`](@ref), [`simulate_agf`](@ref), and [`critical_migration_bounds`](@ref): coupled migration–selection–drift dynamics under climate velocity ``v_{\text{climate}}``, exact safe migration windows ``[m_{\min}, m_{\max}]``, and swamping versus evolutionary-rescue diagnostics.
  - [`optimal_broodstock_split`](@ref): joint optimisation of supportive-breeding stocking fraction ``x`` and unstocked wild split-refuge fraction ``r_{\text{refuge}}`` built directly on `EffectivePopulationSize.ryman_laikre_ne`.
- **Heritability estimation and phenotyping trial design**
  - [`estimate_heritability`](@ref): `:parent_offspring` OLS regression, one-way and nested sire/dam `:half_sib` ANOVA with exact Swiger/Satterthwaite standard errors, and exact spectral Profile REML `:animal_model` using `EffectivePopulationSize.pedigree_kinship` (with fixed-effect covariates, missing phenotypes, Fisher-information SEs, and Henderson BLUP breeding values).
  - [`phenotyping_study_power`](@ref): exact finite-sample ``F``- and ``t``-distribution statistical power and optional Monte Carlo verification.
- **Optional weak-dependency extensions**
  - `DecisionAnalysis.jl`: `PhenotypingStudy <: DecisionAnalysis.AbstractStudyDesign` ([`phenotyping_study`](@ref)) with exact minimal sufficient-statistic simulation and likelihood, plus [`phenotyping_enbs_curve`](@ref) for EVSI/ENBS trial sizing.
  - `PopulationViability.jl`: [`agf_to_genetic_rescue_spec`](@ref) bridging AGF and DMI/Lynch outbreeding models into stochastic demographic–genetic PVA.
  - `ModelProvenance.jl`: [`heritability_to_literature_parameter`](@ref) tagging empirical, proxy-taxon, and knowledge-gap heritability records.
  - `ResilienceCore.jl`: [`breeding_derivation_event`](@ref) emitting immutable audit events for compositional `ModelLedger` trails.

## Installation

```julia
using Pkg
Pkg.add(url = "https://github.com/ecorecipes/AssistedAdaptationDesign.jl")
```

## Quick Start

```julia
using AssistedAdaptationDesign

# 1. Multi-trait selection with Bulmer erosion & Kempthorne-Nordskog restriction
G = [0.40 -0.15; -0.15 0.30]
P = [1.00 -0.10; -0.10 1.00]
prog = SelectionProgramme(
    G, P;
    trait_names = [:thermal_ctmax, :fecundity],
    economic_weights = [1.0, 0.0],
    restricted_traits = [2],
    truncation_fraction = 0.15,
    n_generations = 10,
    ne = 60.0,
    r_G_wild = [0.65, 0.80],
    wild_h2_ratio = [0.60, 0.90],
)
traj = simulate_selection_response(prog)

# 2. Safe assisted gene flow migration window
agf = AssistedGeneFlowModel(; v_climate = 0.16, donor_mismatch = 2.0, omega2 = 6.0, V_A0 = 0.25)
bounds = critical_migration_bounds(agf)
```
