"""
    AssistedAdaptationDesign

Pure-MIT, Catlab-free Julia 1.13 package for quantitative-genetic assisted adaptation,
selective breeding, outbreeding-depression screening, assisted gene flow with Ryman–Laikre
refuge allocation, and heritability phenotyping study design for the `ecorecipes` ecosystem.

Provides:
- **Multi-trait selective breeding, Bulmer erosion, and ``G \\times E`` transfer**:
  [`SelectionProgramme`](@ref), [`SelectionTrajectory`](@ref),
  [`simulate_selection_response`](@ref), [`smith_hazel_index`](@ref) (including
  Kempthorne–Nordskog restricted selection indices), [`truncation_selection_intensity`](@ref),
  [`bulmer_equilibrium_variance`](@ref), and [`gxe_correlated_response`](@ref) (Falconer
  1952), reusing `EffectivePopulationSize.lande_response` and `gp_transfer_accuracy`.
- **Outbreeding depression and hybrid breakdown**: [`LynchEpistasisModel`](@ref),
  [`lynch_coefficients`](@ref), [`hybrid_generation_mean`](@ref), and
  [`fit_lynch_epistasis`](@ref) (Lynch 1991 / Mather & Jinks 1982); [`DMIModel`](@ref),
  [`dmi_breakdown_score`](@ref), [`dmi_generation_fitness`](@ref), and
  [`simulate_hybrid_breakdown`](@ref) (Orr 1995; Turelli & Orr 2000).
- **Assisted gene flow (AGF) and Ryman–Laikre split-population refuges**:
  [`AssistedGeneFlowModel`](@ref), [`simulate_agf`](@ref),
  [`critical_migration_bounds`](@ref), [`optimal_broodstock_split`](@ref),
  [`DynamicBroodstockModel`](@ref), [`simulate_dynamic_broodstock`](@ref), and
  [`dynamic_broodstock_split`](@ref) built on `EffectivePopulationSize.ryman_laikre_ne`.
- **Heritability estimation and phenotyping trial design**: [`HeritabilityEstimate`](@ref),
  [`estimate_heritability`](@ref) (`:parent_offspring`, `:half_sib`, and exact spectral
  Profile REML `:animal_model` using `EffectivePopulationSize.pedigree_kinship`),
  [`pedigree_relationship_matrix`](@ref), and [`phenotyping_study_power`](@ref).
- **Optional weak-dependency extensions**: `DecisionAnalysis` ([`phenotyping_study`](@ref),
  [`phenotyping_enbs_curve`](@ref)), `PopulationViability`
  ([`agf_to_genetic_rescue_spec`](@ref)), `ModelProvenance`
  ([`heritability_to_literature_parameter`](@ref)), and `ResilienceCore`
  ([`breeding_derivation_event`](@ref)).
"""
module AssistedAdaptationDesign

using Distributions: Beta, Chisq, FDist, NoncentralT, Normal, TDist, ccdf, cdf, cquantile,
    pdf, quantile
using EcologicalInterfaces: EcologicalInterfaces, NoIntervention, apply_action, outcome,
    simulate, with_parameters
using EffectivePopulationSize: GeneticCovarianceSpec, PedigreeData, gp_transfer_accuracy,
    lande_response, pedigree_kinship, ryman_laikre_ne
using LinearAlgebra: Diagonal, I, SymTridiagonal, Symmetric, cholesky, dot, eigen, eigmin,
    issuccess, logdet, tr
using Optim: Optim, Brent, optimize
using Random: AbstractRNG, Xoshiro
using Statistics: mean, std, var
using Tables: Tables

# Typed errors
export AssistedAdaptationError, AdaptationDomainError, MissingAdaptationExtensionError

# Multi-trait selection, Smith-Hazel & Kempthorne-Nordskog index, Bulmer erosion, G x E
export SelectionProgramme, SelectionTrajectory, SelectionIndexResult
export truncation_selection_intensity, bulmer_equilibrium_variance, gxe_correlated_response,
    smith_hazel_index, simulate_selection_response

# Outbreeding depression & hybrid breakdown (Lynch 1991 & Orr / Turelli-Orr DMI)
export LynchEpistasisModel, LynchFitResult, DMIModel, HybridBreakdownTrajectory
export lynch_coefficients, hybrid_generation_mean, fit_lynch_epistasis,
    dmi_breakdown_score, dmi_generation_fitness, simulate_hybrid_breakdown

# Assisted gene flow (AGF) & Ryman-Laikre split-population refuge optimisation
export AssistedGeneFlowModel, AGFTrajectory, AGFMigrationBounds, BroodstockSplitResult,
    DynamicBroodstockModel, DynamicBroodstockTrajectory, DynamicBroodstockSplitResult
export simulate_agf, critical_migration_bounds, optimal_broodstock_split,
    simulate_dynamic_broodstock, dynamic_broodstock_split

# Heritability (h^2) estimation & phenotyping study power
export HeritabilityEstimate, PhenotypingPowerResult
export pedigree_relationship_matrix, estimate_heritability, phenotyping_study_power

# Weak-dependency extension entry points
export phenotyping_study, phenotyping_enbs_curve, agf_to_genetic_rescue_spec,
    heritability_to_literature_parameter, breeding_derivation_event

include("errors.jl")
include("selection_design.jl")
include("outbreeding.jl")
include("gene_flow.jl")
include("heritability_studies.jl")
include("interfaces.jl")

end # module AssistedAdaptationDesign
