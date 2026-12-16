# EcologicalInterfaces adapter verbs, Tables.jl row/column interfaces, plain-text ASCII
# Base.show formatting, and zero-overwrite weak-dependency extension entry points.

# ==============================================================================
# 1. EcologicalInterfaces Adapter Verbs on AssistedGeneFlowModel & SelectionProgramme
# ==============================================================================

function _rebuild_agf(
        m::AssistedGeneFlowModel;
        r_max = m.r_max, carrying_capacity = m.carrying_capacity,
        omega2 = m.omega2, V_A0 = m.V_A0, V_E = m.V_E, V_M = m.V_M,
        v_climate = m.v_climate, theta0 = m.theta0, z0 = m.z0,
        donor_mismatch = m.donor_mismatch, donor_V_A = m.donor_V_A,
        donor_tracks_climate = m.donor_tracks_climate,
        migration_rate = m.migration_rate, ne_nc_ratio = m.ne_nc_ratio,
        N0 = m.N0, outbreeding_penalty = m.outbreeding_penalty,
        n_generations = m.n_generations,
        extinction_threshold = m.extinction_threshold,
    )::AssistedGeneFlowModel
    return AssistedGeneFlowModel(;
        r_max, carrying_capacity, omega2, V_A0, V_E, V_M, v_climate, theta0, z0,
        donor_mismatch, donor_V_A, donor_tracks_climate, migration_rate, ne_nc_ratio,
        N0, outbreeding_penalty, n_generations, extinction_threshold,
    )
end

EcologicalInterfaces.with_parameters(m::AssistedGeneFlowModel, ::Nothing) = m

function EcologicalInterfaces.with_parameters(m::AssistedGeneFlowModel, θ::NamedTuple)
    isempty(θ) && return m
    return _rebuild_agf(
        m;
        r_max = get(θ, :r_max, m.r_max),
        carrying_capacity = get(θ, :carrying_capacity, m.carrying_capacity),
        omega2 = get(θ, :omega2, m.omega2),
        V_A0 = get(θ, :V_A0, m.V_A0),
        V_E = get(θ, :V_E, m.V_E),
        V_M = get(θ, :V_M, m.V_M),
        v_climate = get(θ, :v_climate, m.v_climate),
        theta0 = get(θ, :theta0, m.theta0),
        z0 = get(θ, :z0, m.z0),
        donor_mismatch = get(θ, :donor_mismatch, m.donor_mismatch),
        donor_V_A = get(θ, :donor_V_A, m.donor_V_A),
        donor_tracks_climate = get(θ, :donor_tracks_climate, m.donor_tracks_climate),
        migration_rate = get(θ, :migration_rate, m.migration_rate),
        ne_nc_ratio = get(θ, :ne_nc_ratio, m.ne_nc_ratio),
        N0 = get(θ, :N0, m.N0),
        outbreeding_penalty = get(θ, :outbreeding_penalty, m.outbreeding_penalty),
        n_generations = get(θ, :n_generations, m.n_generations),
        extinction_threshold = get(θ, :extinction_threshold, m.extinction_threshold),
    )
end

EcologicalInterfaces.apply_action(m::AssistedGeneFlowModel, ::Nothing) = m
EcologicalInterfaces.apply_action(m::AssistedGeneFlowModel, ::NoIntervention) = m

function EcologicalInterfaces.apply_action(m::AssistedGeneFlowModel, action::NamedTuple)
    isempty(action) && return m
    return EcologicalInterfaces.with_parameters(m, action)
end

function EcologicalInterfaces.apply_action(m::AssistedGeneFlowModel, f::Function)
    res = f(m)
    res isa AssistedGeneFlowModel || throw(
        ArgumentError("action callable must return an AssistedGeneFlowModel, got $(typeof(res))"),
    )
    return res
end

function EcologicalInterfaces.simulate(
        m::AssistedGeneFlowModel; rng::AbstractRNG = Xoshiro(1),
    )
    _ = rng
    return simulate_agf(m)
end

function EcologicalInterfaces.outcome(tr::AGFTrajectory)
    return (;
        final_abundance = tr.final_abundance,
        min_abundance = tr.min_abundance,
        persisted = tr.persisted ? 1.0 : 0.0,
        final_lag = abs(tr.lag[end]),
        final_V_A = tr.V_A[end],
        final_N_e = tr.N_e[end],
        mean_growth_rate = mean(tr.growth_rate),
    )
end

function EcologicalInterfaces.outcome(::AssistedGeneFlowModel, tr::AGFTrajectory)
    return EcologicalInterfaces.outcome(tr)
end

function EcologicalInterfaces.simulate(
        prog::SelectionProgramme; rng::AbstractRNG = Xoshiro(1),
    )
    _ = rng
    return simulate_selection_response(prog)
end

function EcologicalInterfaces.outcome(tr::SelectionTrajectory)
    target_gain = sum(tr.mean_phenotype[end, j] for j in tr.programme.target_traits)
    wild_target_gain = sum(tr.cumulative_wild_response[end, j] for j in tr.programme.target_traits)
    return (;
        target_gain = target_gain,
        wild_target_gain = wild_target_gain,
        pleiotropic_load = tr.pleiotropic_load[end],
        final_variance_retention = tr.variance_retention[end],
        final_index_heritability = tr.index_heritability[end],
    )
end

function EcologicalInterfaces.outcome(::SelectionProgramme, tr::SelectionTrajectory)
    return EcologicalInterfaces.outcome(tr)
end

# ==============================================================================
# 2. Weak-Dependency Extension Entry Points (`Base.get_extension`)
# ==============================================================================

"""
    phenotyping_study(parameter::Symbol = :h2; n_families = 20, offspring_per_family = 10,
                      design = :half_sib, phenotypic_sd = 1.0, known_vp = false,
                      cost = 0.0) -> PhenotypingStudy

Construct a `PhenotypingStudy <: DecisionAnalysis.AbstractStudyDesign` representing a
paternal half-sib (`design = :half_sib`) or midparent–offspring (`design = :parent_offspring`)
heritability phenotyping trial with exact sufficient-statistic simulation (`simulate_study`)
and exact likelihood (`study_loglikelihood`) for sample-based EVSI in `DecisionAnalysis.jl`.

Requires loading `DecisionAnalysis.jl` (`AssistedAdaptationDesignDecisionAnalysisExt`).
"""
function phenotyping_study(args...; kwargs...)
    ext = Base.get_extension(
        AssistedAdaptationDesign, :AssistedAdaptationDesignDecisionAnalysisExt,
    )
    ext === nothing &&
        throw(MissingAdaptationExtensionError(:phenotyping_study, :DecisionAnalysis))
    return ext._phenotyping_study(args...; kwargs...)
end

"""
    phenotyping_enbs_curve(problem, parameter::Symbol = :h2;
                           family_counts = [5, 10, 15, 20, 30, 50],
                           offspring_per_family = 10, design = :half_sib,
                           setup_cost = 0.0, per_family_cost = 0.0,
                           population = 1.0, horizon = nothing, discount = 0.0,
                           method = :importance_sampling, seed = 1,
                           datasets = nothing, phenotypic_sd = 1.0,
                           known_vp = false) -> NamedTuple

Evaluate Expected Value of Sample Information (`evsi`) and Expected Net Benefit of Sampling
(`enbs`) across a sweep of `family_counts` for a [`phenotyping_study`](@ref) against a
`DecisionAnalysis.DecisionProblem`, returning `(; curve, estimates, optimal, evpi)`.

Requires loading `DecisionAnalysis.jl` (`AssistedAdaptationDesignDecisionAnalysisExt`).
"""
function phenotyping_enbs_curve(args...; kwargs...)
    ext = Base.get_extension(
        AssistedAdaptationDesign, :AssistedAdaptationDesignDecisionAnalysisExt,
    )
    ext === nothing &&
        throw(MissingAdaptationExtensionError(:phenotyping_enbs_curve, :DecisionAnalysis))
    return ext._phenotyping_enbs_curve(args...; kwargs...)
end

"""
    agf_to_genetic_rescue_spec(agf::AssistedGeneFlowModel, demography;
                               n0 = agf.N0, dmi_model = nothing,
                               lynch_model = nothing,
                               lethal_equivalents_survival = nothing,
                               lethal_equivalents_fecundity = 0.0,
                               generation_length = 1.0, initial_inbreeding = 0.0,
                               purging_rate = 0.0, horizon = agf.n_generations,
                               n_reps = 500, pulse_size = nothing, frequency = 1,
                               start_time = 1, kwargs...) -> PopulationViability.GeneticRescueSpec

Convert an [`AssistedGeneFlowModel`](@ref) (optionally paired with a [`DMIModel`](@ref) or
[`LynchEpistasisModel`](@ref) to derive `outbreeding_penalty`) into a
`PopulationViability.GeneticRescueSpec` for coupled stochastic demographic–genetic viability
simulation.

Requires loading `PopulationViability.jl` (`AssistedAdaptationDesignPopulationViabilityExt`).
"""
function agf_to_genetic_rescue_spec(args...; kwargs...)
    ext = Base.get_extension(
        AssistedAdaptationDesign, :AssistedAdaptationDesignPopulationViabilityExt,
    )
    ext === nothing && throw(
        MissingAdaptationExtensionError(:agf_to_genetic_rescue_spec, :PopulationViability),
    )
    return ext._agf_to_genetic_rescue_spec(args...; kwargs...)
end

"""
    heritability_to_literature_parameter(est::HeritabilityEstimate, name::Symbol;
                                         label = nothing, grade = :empirical,
                                         citation_keys = String[],
                                         source_system = "Focal phenotyping trial",
                                         uncertainty_axis = :epistemic,
                                         transfer_bias_note = "",
                                         notes = nothing,
                                         lower = nothing,
                                         upper = nothing) -> ModelProvenance.LiteratureParameter
    heritability_to_literature_parameter(name::Symbol, value::Real, lower::Real,
                                         upper::Real; grade = :knowledge_gap,
                                         kwargs...) -> ModelProvenance.LiteratureParameter

Convert a [`HeritabilityEstimate`](@ref) (or a scoping/proxy heritability interval) into a
machine-auditable `ModelProvenance.LiteratureParameter` recording evidence grade
(`:empirical`, `:meta_analysis`, `:proxy_taxon`, `:expert_elicitation`, or
`:knowledge_gap`), clamped `[0, 1]` uncertainty bounds, and trial diagnostics.

Requires loading `ModelProvenance.jl` (`AssistedAdaptationDesignModelProvenanceExt`).
"""
function heritability_to_literature_parameter(args...; kwargs...)
    ext = Base.get_extension(
        AssistedAdaptationDesign, :AssistedAdaptationDesignModelProvenanceExt,
    )
    ext === nothing && throw(
        MissingAdaptationExtensionError(
            :heritability_to_literature_parameter, :ModelProvenance,
        ),
    )
    return ext._heritability_to_literature_parameter(args...; kwargs...)
end

"""
    breeding_derivation_event(obj; target = nothing, inputs = Symbol[],
                              verification = :checked_runtime,
                              error_bound = nothing,
                              note = nothing) -> ResilienceCore.DerivationEvent

Emit an immutable `ResilienceCore.DerivationEvent` recording a quantitative-genetic design,
selection trajectory, outbreeding assessment, assisted-gene-flow plan, broodstock refuge
allocation, or heritability estimation step for compositional audit trails.

Requires loading `ResilienceCore.jl` (`AssistedAdaptationDesignResilienceCoreExt`).
"""
function breeding_derivation_event(args...; kwargs...)
    ext = Base.get_extension(
        AssistedAdaptationDesign, :AssistedAdaptationDesignResilienceCoreExt,
    )
    ext === nothing &&
        throw(MissingAdaptationExtensionError(:breeding_derivation_event, :ResilienceCore))
    return ext._breeding_derivation_event(args...; kwargs...)
end

# ==============================================================================
# 3. Tables.jl Row and Column Interfaces
# ==============================================================================

const _SEL_TRAJ_COLS = (
    :generation, :target_mean, :wild_target_mean, :index_heritability,
    :variance_retention, :pleiotropic_load,
)
const _SEL_TRAJ_ROW = NamedTuple{
    _SEL_TRAJ_COLS, Tuple{Int, Float64, Float64, Float64, Float64, Float64},
}

Tables.istable(::Type{SelectionTrajectory}) = true
Tables.rowaccess(::Type{SelectionTrajectory}) = true
Tables.columnaccess(::Type{SelectionTrajectory}) = true
function Tables.schema(::SelectionTrajectory)
    return Tables.Schema(_SEL_TRAJ_COLS, (Int, Float64, Float64, Float64, Float64, Float64))
end
function Tables.rows(tr::SelectionTrajectory)::Vector{_SEL_TRAJ_ROW}
    n = length(tr.generations)
    t_idx = tr.programme.target_traits
    out = Vector{_SEL_TRAJ_ROW}(undef, n)
    for i in 1:n
        tm = sum(tr.mean_phenotype[i, j] for j in t_idx)
        wm = sum(tr.cumulative_wild_response[i, j] for j in t_idx)
        out[i] = NamedTuple{_SEL_TRAJ_COLS}(
            (
                tr.generations[i], tm, wm, tr.index_heritability[i],
                tr.variance_retention[i], tr.pleiotropic_load[i],
            ),
        )
    end
    return out
end
function Tables.columns(tr::SelectionTrajectory)
    n = length(tr.generations)
    t_idx = tr.programme.target_traits
    tm = Float64[sum(tr.mean_phenotype[i, j] for j in t_idx) for i in 1:n]
    wm = Float64[sum(tr.cumulative_wild_response[i, j] for j in t_idx) for i in 1:n]
    return NamedTuple{_SEL_TRAJ_COLS}(
        (
            copy(tr.generations), tm, wm, copy(tr.index_heritability),
            copy(tr.variance_retention), copy(tr.pleiotropic_load),
        ),
    )
end

const _HYB_TRAJ_COLS = (
    :generation, :mean_fitness, :pair_fitness, :incompatible_load,
    :freq_A, :freq_B, :gamete_ab, :gamete_Ab, :gamete_aB, :gamete_AB,
)
const _HYB_TRAJ_ROW = NamedTuple{
    _HYB_TRAJ_COLS,
    Tuple{
        Int, Float64, Float64, Float64, Float64, Float64, Float64, Float64, Float64, Float64,
    },
}

Tables.istable(::Type{HybridBreakdownTrajectory}) = true
Tables.rowaccess(::Type{HybridBreakdownTrajectory}) = true
Tables.columnaccess(::Type{HybridBreakdownTrajectory}) = true
function Tables.schema(::HybridBreakdownTrajectory)
    return Tables.Schema(
        _HYB_TRAJ_COLS,
        (Int, Float64, Float64, Float64, Float64, Float64, Float64, Float64, Float64, Float64),
    )
end
function Tables.rows(tr::HybridBreakdownTrajectory)::Vector{_HYB_TRAJ_ROW}
    n = length(tr.generations)
    out = Vector{_HYB_TRAJ_ROW}(undef, n)
    for i in 1:n
        out[i] = NamedTuple{_HYB_TRAJ_COLS}(
            (
                tr.generations[i], tr.mean_fitness[i], tr.pair_fitness[i],
                tr.incompatible_load[i], tr.freq_A[i], tr.freq_B[i],
                tr.gamete_ab[i], tr.gamete_Ab[i], tr.gamete_aB[i], tr.gamete_AB[i],
            ),
        )
    end
    return out
end
function Tables.columns(tr::HybridBreakdownTrajectory)
    return NamedTuple{_HYB_TRAJ_COLS}(
        (
            copy(tr.generations), copy(tr.mean_fitness), copy(tr.pair_fitness),
            copy(tr.incompatible_load), copy(tr.freq_A), copy(tr.freq_B),
            copy(tr.gamete_ab), copy(tr.gamete_Ab), copy(tr.gamete_aB), copy(tr.gamete_AB),
        ),
    )
end

const _AGF_TRAJ_COLS = (
    :generation, :abundance, :mean_phenotype, :optimum, :lag, :V_A, :N_e,
)
const _AGF_TRAJ_ROW = NamedTuple{
    _AGF_TRAJ_COLS, Tuple{Int, Float64, Float64, Float64, Float64, Float64, Float64},
}

Tables.istable(::Type{AGFTrajectory}) = true
Tables.rowaccess(::Type{AGFTrajectory}) = true
Tables.columnaccess(::Type{AGFTrajectory}) = true
function Tables.schema(::AGFTrajectory)
    return Tables.Schema(
        _AGF_TRAJ_COLS, (Int, Float64, Float64, Float64, Float64, Float64, Float64),
    )
end
function Tables.rows(tr::AGFTrajectory)::Vector{_AGF_TRAJ_ROW}
    n = length(tr.generations)
    out = Vector{_AGF_TRAJ_ROW}(undef, n)
    for i in 1:n
        out[i] = NamedTuple{_AGF_TRAJ_COLS}(
            (
                tr.generations[i], tr.abundance[i], tr.mean_phenotype[i],
                tr.optimum[i], tr.lag[i], tr.V_A[i], tr.N_e[i],
            ),
        )
    end
    return out
end
function Tables.columns(tr::AGFTrajectory)
    return NamedTuple{_AGF_TRAJ_COLS}(
        (
            copy(tr.generations), copy(tr.abundance), copy(tr.mean_phenotype),
            copy(tr.optimum), copy(tr.lag), copy(tr.V_A), copy(tr.N_e),
        ),
    )
end

Tables.istable(::Type{BroodstockSplitResult}) = true
Tables.rowaccess(::Type{BroodstockSplitResult}) = true
Tables.columnaccess(::Type{BroodstockSplitResult}) = true
function Tables.schema(::BroodstockSplitResult)
    return Tables.Schema(
        _BROODSTOCK_GRID_NAMES,
        (Float64, Float64, Float64, Float64, Float64, Float64, Float64, Float64, Bool),
    )
end
Tables.rows(res::BroodstockSplitResult) = res.grid
function Tables.columns(res::BroodstockSplitResult)
    n = length(res.grid)
    c1 = Vector{Float64}(undef, n)
    c2 = Vector{Float64}(undef, n)
    c3 = Vector{Float64}(undef, n)
    c4 = Vector{Float64}(undef, n)
    c5 = Vector{Float64}(undef, n)
    c6 = Vector{Float64}(undef, n)
    c7 = Vector{Float64}(undef, n)
    c8 = Vector{Float64}(undef, n)
    c9 = Vector{Bool}(undef, n)
    for (i, r) in enumerate(res.grid)
        c1[i] = r.refuge_fraction
        c2[i] = r.stocking_fraction
        c3[i] = r.effective_captive_share
        c4[i] = r.stocked_ne
        c5[i] = r.refuge_ne
        c6[i] = r.combined_ne
        c7[i] = r.ne_ratio
        c8[i] = r.adaptive_gain
        c9[i] = r.feasible
    end
    return NamedTuple{_BROODSTOCK_GRID_NAMES}((c1, c2, c3, c4, c5, c6, c7, c8, c9))
end

# ==============================================================================
# 4. Plain-Text ASCII Base.show Methods
# ==============================================================================

function _fmt_num(x::Real; digits::Int = 4)::String
    isnan(x) && return "NaN"
    isinf(x) && return x > 0 ? "Inf" : "-Inf"
    return string(round(Float64(x); digits))
end

function Base.show(io::IO, ::MIME"text/plain", r::SelectionIndexResult)
    kind = isempty(r.restricted_traits) && r.constraint_matrix === nothing ?
        "unconstrained" : "restricted"
    println(io, "SelectionIndexResult ($kind, $(length(r.weights)) traits):")
    println(io, "  accuracy r_IH = ", _fmt_num(r.accuracy), ", aggregate gain/i = ", _fmt_num(r.expected_aggregate_gain))
    println(io, "  weights b     = ", round.(r.weights; digits = 4))
    println(io, "  unit response = ", round.(r.expected_unit_response; digits = 4))
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", tr::SelectionTrajectory)
    m = size(tr.mean_phenotype, 2)
    println(
        io, "SelectionTrajectory (", tr.programme.n_generations, " generations, ", m,
        " traits, bulmer=", tr.programme.bulmer, ", Ne=", _fmt_num(tr.programme.ne; digits = 1),
        "):",
    )
    println(io, "  final mean phenotype  = ", round.(vec(tr.mean_phenotype[end, :]); digits = 4))
    println(io, "  final wild response   = ", round.(vec(tr.cumulative_wild_response[end, :]); digits = 4))
    println(
        io, "  variance retention    = ", _fmt_num(tr.variance_retention[end]),
        ", pleiotropic load = ", _fmt_num(tr.pleiotropic_load[end]),
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", m::LynchEpistasisModel)
    println(io, "LynchEpistasisModel (metric=:", m.metric, ", c=", _fmt_num(m.recombination_rate), "):")
    println(
        io, "  z0=", _fmt_num(m.z0), ", a=", _fmt_num(m.a), ", d=", _fmt_num(m.d),
        ", aa=", _fmt_num(m.aa), ", ad=", _fmt_num(m.ad), ", dd=", _fmt_num(m.dd),
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", m::DMIModel)
    println(
        io, "DMIModel (K=", _fmt_num(m.K; digits = 1), ", n_DMI=",
        _fmt_num(m.n_incompatibilities; digits = 2), ", s=", _fmt_num(m.s), "):",
    )
    println(
        io, "  dominance (h0, h1, h2) = (", _fmt_num(m.h0; digits = 2), ", ",
        _fmt_num(m.h1; digits = 2), ", ", _fmt_num(m.h2; digits = 2), "), c=",
        _fmt_num(m.recombination_rate; digits = 2),
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", b::AGFMigrationBounds)
    println(
        io, "AGFMigrationBounds (feasible=", b.rescue_feasible,
        ", requires_agf=", b.requires_agf, ", swamping_risk=", b.swamping_risk, "):",
    )
    println(
        io, "  safe window [m_min, m_max] = [", _fmt_num(b.m_min), ", ",
        _fmt_num(b.m_max), "], m_opt = ", _fmt_num(b.m_opt),
    )
    println(
        io, "  r*(0) = ", _fmt_num(b.no_agf_growth_rate),
        ", r*(m_opt) = ", _fmt_num(b.max_growth_rate),
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", r::BroodstockSplitResult)
    println(
        io, "BroodstockSplitResult (feasible=", r.feasible, ", Ne_w=",
        _fmt_num(r.baseline_ne_wild; digits = 1), ", Ne_c=",
        _fmt_num(r.ne_captive; digits = 1), ", min_ne_ratio=",
        _fmt_num(r.min_ne_ratio; digits = 2), "):",
    )
    println(
        io, "  optimal stocking x* = ", _fmt_num(r.optimal_stocking_fraction),
        ", refuge r* = ", _fmt_num(r.optimal_refuge_fraction),
        ", objective = ", _fmt_num(r.optimal_objective),
    )
    println(
        io, "  combined Ne = ", _fmt_num(r.combined_ne; digits = 2),
        " (ratio = ", _fmt_num(r.ne_ratio), ")",
    )
    return nothing
end

const _DYN_TRAJ_COLS = (
    :t, :x1, :x2, :R, :z1, :V_A1, :F1, :ne_wild, :ne_combined,
)
const _DYN_TRAJ_ROW = NamedTuple{
    _DYN_TRAJ_COLS,
    Tuple{
        Float64, Float64, Float64, Float64, Float64, Float64, Float64, Float64, Float64,
    },
}

Tables.istable(::Type{DynamicBroodstockTrajectory}) = true
Tables.rowaccess(::Type{DynamicBroodstockTrajectory}) = true
Tables.columnaccess(::Type{DynamicBroodstockTrajectory}) = true
function Tables.schema(::DynamicBroodstockTrajectory)
    return Tables.Schema(
        _DYN_TRAJ_COLS,
        (Float64, Float64, Float64, Float64, Float64, Float64, Float64, Float64, Float64),
    )
end
function Tables.rows(tr::DynamicBroodstockTrajectory)::Vector{_DYN_TRAJ_ROW}
    n = length(tr.t)
    out = Vector{_DYN_TRAJ_ROW}(undef, n)
    for i in 1:n
        out[i] = NamedTuple{_DYN_TRAJ_COLS}(
            (
                tr.t[i], tr.x1[i], tr.x2[i], tr.R[i], tr.z1[i],
                tr.V_A1[i], tr.F1[i], tr.ne_wild[i], tr.ne_combined[i],
            ),
        )
    end
    return out
end
function Tables.columns(tr::DynamicBroodstockTrajectory)
    return NamedTuple{_DYN_TRAJ_COLS}(
        (
            copy(tr.t), copy(tr.x1), copy(tr.x2), copy(tr.R), copy(tr.z1),
            copy(tr.V_A1), copy(tr.F1), copy(tr.ne_wild), copy(tr.ne_combined),
        ),
    )
end

Tables.istable(::Type{DynamicBroodstockSplitResult}) = true
Tables.rowaccess(::Type{DynamicBroodstockSplitResult}) = true
Tables.columnaccess(::Type{DynamicBroodstockSplitResult}) = true
function Tables.schema(::DynamicBroodstockSplitResult)
    return Tables.Schema(
        _DYN_BROODSTOCK_GRID_NAMES,
        (
            Float64, Float64, Float64, Float64,
            Float64, Float64, Float64,
            Float64, Float64, Float64,
            Float64, Float64, Bool, Bool, Bool,
        ),
    )
end
Tables.rows(r::DynamicBroodstockSplitResult) = r.grid
function Tables.columns(r::DynamicBroodstockSplitResult)
    return NamedTuple{_DYN_BROODSTOCK_GRID_NAMES}(
        (
            Float64[row.habitat_effort for row in r.grid],
            Float64[row.refuge_fraction for row in r.grid],
            Float64[row.stocking_fraction for row in r.grid],
            Float64[row.effective_captive_share for row in r.grid],
            Float64[row.static_combined_ne for row in r.grid],
            Float64[row.harmonic_combined_ne for row in r.grid],
            Float64[row.ne_ratio_harmonic for row in r.grid],
            Float64[row.final_inbreeding for row in r.grid],
            Float64[row.final_focal_abundance for row in r.grid],
            Float64[row.final_native_abundance for row in r.grid],
            Float64[row.copersistence_index for row in r.grid],
            Float64[row.objective for row in r.grid],
            Bool[row.genetic_ok for row in r.grid],
            Bool[row.community_ok for row in r.grid],
            Bool[row.feasible for row in r.grid],
        ),
    )
end

function Base.show(io::IO, ::MIME"text/plain", tr::DynamicBroodstockTrajectory)
    println(
        io, "DynamicBroodstockTrajectory (x=", _fmt_num(tr.stocking_fraction; digits = 2),
        ", r=", _fmt_num(tr.refuge_fraction; digits = 2),
        ", uH=", _fmt_num(tr.habitat_effort; digits = 2), "):",
    )
    println(
        io, "  final (x1, x2, R) = (", _fmt_num(tr.final_x1), ", ",
        _fmt_num(tr.final_x2), ", ", _fmt_num(tr.final_R), "), D = ",
        _fmt_num(tr.copersistence_index),
    )
    println(
        io, "  Ne_static = ", _fmt_num(tr.static_combined_ne; digits = 1),
        ", Ne_harmonic = ", _fmt_num(tr.harmonic_combined_ne; digits = 1),
        ", F1 = ", _fmt_num(tr.final_F1),
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", r::DynamicBroodstockSplitResult)
    println(
        io, "DynamicBroodstockSplitResult (feasible=", r.feasible,
        ", Ne_w0=", _fmt_num(r.baseline_ne_wild; digits = 1),
        ", Ne_c=", _fmt_num(r.ne_captive; digits = 1),
        ", min_ne_ratio=", _fmt_num(r.min_ne_ratio; digits = 2),
        ", max_F=", _fmt_num(r.max_inbreeding; digits = 2), "):",
    )
    println(
        io, "  optimal (x*, r*, uH*) = (", _fmt_num(r.optimal_stocking_fraction), ", ",
        _fmt_num(r.optimal_refuge_fraction), ", ", _fmt_num(r.optimal_habitat_effort),
        "), objective = ", _fmt_num(r.optimal_objective),
    )
    println(
        io, "  Ne_harm = ", _fmt_num(r.harmonic_combined_ne; digits = 2),
        " (ratio = ", _fmt_num(r.ne_ratio_harmonic), "), F1 = ",
        _fmt_num(r.final_inbreeding), ", (x1, x2) = (",
        _fmt_num(r.final_focal_abundance), ", ", _fmt_num(r.final_native_abundance), ")",
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", e::HeritabilityEstimate)
    println(
        io, "HeritabilityEstimate (method=:", e.method, ", n_obs=", e.n_obs,
        ", n_families=", e.n_families, "):",
    )
    println(
        io, "  h^2 = ", _fmt_num(e.h2), " +/- ", _fmt_num(e.se), " (",
        round(Int, 100 * e.conf_level), "% CI: [", _fmt_num(e.ci_lower), ", ",
        _fmt_num(e.ci_upper), "])",
    )
    println(
        io, "  V_A = ", _fmt_num(e.va), ", V_D = ", _fmt_num(e.vd),
        ", V_E = ", _fmt_num(e.ve), ", V_P = ", _fmt_num(e.vp),
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", p::PhenotypingPowerResult)
    println(
        io, "PhenotypingPowerResult (design=:", p.design, ", h2=", _fmt_num(p.h2_true; digits = 2),
        ", S=", p.n_families, ", n=", p.offspring_per_family, ", N=", p.total_offspring, "):",
    )
    println(
        io, "  exact power = ", _fmt_num(p.power), " (alpha=", _fmt_num(p.alpha; digits = 3),
        "), asymptotic SE = ", _fmt_num(p.se),
    )
    if isfinite(p.finite_sample_se)
        println(
            io, "  finite-sample (clamp=", p.clamp_h2, "): power = ",
            _fmt_num(p.finite_sample_power), ", E[h2_hat] = ",
            _fmt_num(p.finite_sample_mean_h2), ", SE = ", _fmt_num(p.finite_sample_se),
            ", MSE = ", _fmt_num(p.finite_sample_mse),
        )
    end
    return nothing
end
