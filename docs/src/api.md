# API Reference

```@meta
CurrentModule = AssistedAdaptationDesign
```

## Module Overview

```@docs
AssistedAdaptationDesign
```

## Typed Errors

```@docs
AssistedAdaptationError
AdaptationDomainError
MissingAdaptationExtensionError
```

## Multi-Trait Selection, Bulmer Erosion & G x E

```@docs
SelectionProgramme
SelectionTrajectory
SelectionIndexResult
truncation_selection_intensity
bulmer_equilibrium_variance
gxe_correlated_response
smith_hazel_index
simulate_selection_response
```

## Outbreeding Depression & Hybrid Breakdown

```@docs
LynchEpistasisModel
LynchFitResult
DMIModel
HybridBreakdownTrajectory
lynch_coefficients
hybrid_generation_mean
fit_lynch_epistasis
dmi_breakdown_score
dmi_generation_fitness
simulate_hybrid_breakdown
```

## Assisted Gene Flow & Ryman–Laikre Refuges

```@docs
AssistedGeneFlowModel
AGFTrajectory
AGFMigrationBounds
BroodstockSplitResult
simulate_agf
critical_migration_bounds
optimal_broodstock_split
```

## Heritability Estimation & Phenotyping Power

```@docs
HeritabilityEstimate
PhenotypingPowerResult
pedigree_relationship_matrix
estimate_heritability
phenotyping_study_power
```

## Weak-Dependency Extensions

```@docs
phenotyping_study
phenotyping_enbs_curve
agf_to_genetic_rescue_spec
heritability_to_literature_parameter
breeding_derivation_event
```
