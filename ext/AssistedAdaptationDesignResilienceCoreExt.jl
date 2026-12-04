"""
    AssistedAdaptationDesignResilienceCoreExt

Weak-dependency extension bridging `AssistedAdaptationDesign.jl` and `ResilienceCore.jl`:
emits immutable `ResilienceCore.DerivationEvent` records for selective breeding programmes,
selection trajectories, selection indices, outbreeding/DMI analyses, assisted gene flow
policies, Ryman–Laikre broodstock refuge allocations, and heritability estimates.
"""
module AssistedAdaptationDesignResilienceCoreExt

using AssistedAdaptationDesign: AGFMigrationBounds, AGFTrajectory, AssistedGeneFlowModel,
    BroodstockSplitResult, DMIModel, HeritabilityEstimate, HybridBreakdownTrajectory,
    LynchEpistasisModel, SelectionIndexResult, SelectionProgramme, SelectionTrajectory,
    dmi_generation_fitness, hybrid_generation_mean
using ResilienceCore: DerivationEvent

function _breeding_derivation_event(
        prog::SelectionProgramme;
        target::Union{Nothing, Symbol} = nothing,
        inputs::AbstractVector{Symbol} = Symbol[],
        verification::Symbol = :checked_runtime,
        error_bound::Union{Nothing, Real} = nothing,
        note::Union{Nothing, AbstractString} = nothing,
    )::DerivationEvent
    tgt = target === nothing ? :selection_programme : target
    witness = Dict{Symbol, Any}(
        :type => :SelectionProgramme,
        :trait_names => copy(prog.trait_names),
        :selection_mode => prog.selection_mode,
        :selection_intensity => prog.selection_intensity,
        :truncation_fraction => prog.truncation_fraction,
        :variance_reduction_k => prog.variance_reduction_k,
        :n_generations => prog.n_generations,
        :ne => prog.ne,
        :bulmer => prog.bulmer,
        :fst_transfer => prog.fst_transfer,
    )
    txt = note === nothing ?
        "Configured $(length(prog.trait_names))-trait SelectionProgramme over $(prog.n_generations) generations (i=$(round(prog.selection_intensity; digits = 3)), bulmer=$(prog.bulmer), Ne=$(prog.ne))." :
        String(note)
    return DerivationEvent(
        :intervene, tgt; inputs = collect(Symbol, inputs), witness, verification,
        error_bound, note = txt,
    )
end

function _breeding_derivation_event(
        tr::SelectionTrajectory;
        target::Union{Nothing, Symbol} = nothing,
        inputs::AbstractVector{Symbol} = Symbol[:selection_programme],
        verification::Symbol = :checked_runtime,
        error_bound::Union{Nothing, Real} = nothing,
        note::Union{Nothing, AbstractString} = nothing,
    )::DerivationEvent
    tgt = target === nothing ? :selection_trajectory : target
    witness = Dict{Symbol, Any}(
        :type => :SelectionTrajectory,
        :n_generations => tr.programme.n_generations,
        :final_mean_phenotype => vec(tr.mean_phenotype[end, :]),
        :final_wild_response => vec(tr.cumulative_wild_response[end, :]),
        :final_variance_retention => tr.variance_retention[end],
        :final_pleiotropic_load => tr.pleiotropic_load[end],
    )
    txt = note === nothing ?
        "Simulated $(tr.programme.n_generations)-generation selection trajectory (var retention=$(round(tr.variance_retention[end]; digits = 3)), pleiotropic load=$(round(tr.pleiotropic_load[end]; digits = 3)))." :
        String(note)
    return DerivationEvent(
        :derive, tgt; inputs = collect(Symbol, inputs), witness, verification,
        error_bound, note = txt,
    )
end

function _breeding_derivation_event(
        idx::SelectionIndexResult;
        target::Union{Nothing, Symbol} = nothing,
        inputs::AbstractVector{Symbol} = Symbol[],
        verification::Symbol = :checked_runtime,
        error_bound::Union{Nothing, Real} = nothing,
        note::Union{Nothing, AbstractString} = nothing,
    )::DerivationEvent
    tgt = target === nothing ? :selection_index : target
    witness = Dict{Symbol, Any}(
        :type => :SelectionIndexResult,
        :weights => copy(idx.weights),
        :economic_weights => copy(idx.economic_weights),
        :accuracy => idx.accuracy,
        :expected_aggregate_gain => idx.expected_aggregate_gain,
        :restricted_traits => copy(idx.restricted_traits),
    )
    txt = note === nothing ?
        "Derived Smith-Hazel selection index (r_IH=$(round(idx.accuracy; digits = 3)), restricted_traits=$(idx.restricted_traits))." :
        String(note)
    return DerivationEvent(
        :derive, tgt; inputs = collect(Symbol, inputs), witness, verification,
        error_bound, note = txt,
    )
end

function _breeding_derivation_event(
        m::LynchEpistasisModel;
        target::Union{Nothing, Symbol} = nothing,
        inputs::AbstractVector{Symbol} = Symbol[],
        verification::Symbol = :checked_runtime,
        error_bound::Union{Nothing, Real} = nothing,
        note::Union{Nothing, AbstractString} = nothing,
    )::DerivationEvent
    tgt = target === nothing ? :lynch_outbreeding : target
    witness = Dict{Symbol, Any}(
        :type => :LynchEpistasisModel,
        :metric => m.metric,
        :recombination_rate => m.recombination_rate,
        :F1_mean => hybrid_generation_mean(m, :F1),
        :F2_mean => hybrid_generation_mean(m, :F2),
    )
    txt = note === nothing ?
        "Specified Lynch (1991) epistasis model (F1=$(round(witness[:F1_mean]; digits = 3)), F2=$(round(witness[:F2_mean]; digits = 3)))." :
        String(note)
    return DerivationEvent(
        :parameterize, tgt; inputs = collect(Symbol, inputs), witness, verification,
        error_bound, note = txt,
    )
end

function _breeding_derivation_event(
        m::DMIModel;
        target::Union{Nothing, Symbol} = nothing,
        inputs::AbstractVector{Symbol} = Symbol[],
        verification::Symbol = :checked_runtime,
        error_bound::Union{Nothing, Real} = nothing,
        note::Union{Nothing, AbstractString} = nothing,
    )::DerivationEvent
    tgt = target === nothing ? :dmi_outbreeding : target
    wf1 = dmi_generation_fitness(m, :F1; exact_two_locus = true)
    wf2 = dmi_generation_fitness(m, :F2; exact_two_locus = true)
    witness = Dict{Symbol, Any}(
        :type => :DMIModel,
        :K => m.K,
        :n_incompatibilities => m.n_incompatibilities,
        :s => m.s,
        :w_F1 => wf1,
        :w_F2 => wf2,
    )
    txt = note === nothing ?
        "Evaluated DMI hybrid breakdown model (n_DMI=$(round(m.n_incompatibilities; digits = 2)), w_F1=$(round(wf1; digits = 3)), w_F2=$(round(wf2; digits = 3)))." :
        String(note)
    return DerivationEvent(
        :parameterize, tgt; inputs = collect(Symbol, inputs), witness, verification,
        error_bound, note = txt,
    )
end

function _breeding_derivation_event(
        agf::AssistedGeneFlowModel;
        target::Union{Nothing, Symbol} = nothing,
        inputs::AbstractVector{Symbol} = Symbol[],
        verification::Symbol = :checked_runtime,
        error_bound::Union{Nothing, Real} = nothing,
        note::Union{Nothing, AbstractString} = nothing,
    )::DerivationEvent
    tgt = target === nothing ? :assisted_gene_flow : target
    witness = Dict{Symbol, Any}(
        :type => :AssistedGeneFlowModel,
        :migration_rate => agf.migration_rate,
        :v_climate => agf.v_climate,
        :donor_mismatch => agf.donor_mismatch,
        :V_A0 => agf.V_A0,
        :outbreeding_penalty => agf.outbreeding_penalty,
    )
    txt = note === nothing ?
        "Configured AssistedGeneFlowModel (m=$(round(agf.migration_rate; digits = 3)), v_climate=$(round(agf.v_climate; digits = 3)), donor_mismatch=$(round(agf.donor_mismatch; digits = 3)))." :
        String(note)
    return DerivationEvent(
        :intervene, tgt; inputs = collect(Symbol, inputs), witness, verification,
        error_bound, note = txt,
    )
end

function _breeding_derivation_event(
        res::BroodstockSplitResult;
        target::Union{Nothing, Symbol} = nothing,
        inputs::AbstractVector{Symbol} = Symbol[],
        verification::Symbol = :checked_runtime,
        error_bound::Union{Nothing, Real} = nothing,
        note::Union{Nothing, AbstractString} = nothing,
    )::DerivationEvent
    tgt = target === nothing ? :broodstock_split : target
    witness = Dict{Symbol, Any}(
        :type => :BroodstockSplitResult,
        :optimal_stocking_fraction => res.optimal_stocking_fraction,
        :optimal_refuge_fraction => res.optimal_refuge_fraction,
        :combined_ne => res.combined_ne,
        :ne_ratio => res.ne_ratio,
        :min_ne_ratio => res.min_ne_ratio,
        :feasible => res.feasible,
    )
    txt = note === nothing ?
        "Optimised Ryman-Laikre broodstock split (x*=$(round(res.optimal_stocking_fraction; digits = 3)), r*=$(round(res.optimal_refuge_fraction; digits = 3)), Ne_ratio=$(round(res.ne_ratio; digits = 3)))." :
        String(note)
    return DerivationEvent(
        :intervene, tgt; inputs = collect(Symbol, inputs), witness, verification,
        error_bound, note = txt,
    )
end

function _breeding_derivation_event(
        est::HeritabilityEstimate;
        target::Union{Nothing, Symbol} = nothing,
        inputs::AbstractVector{Symbol} = Symbol[],
        verification::Symbol = :checked_runtime,
        error_bound::Union{Nothing, Real} = nothing,
        note::Union{Nothing, AbstractString} = nothing,
    )::DerivationEvent
    tgt = target === nothing ? :heritability_estimate : target
    witness = Dict{Symbol, Any}(
        :type => :HeritabilityEstimate,
        :method => est.method,
        :h2 => est.h2,
        :se => est.se,
        :va => est.va,
        :ve => est.ve,
        :vp => est.vp,
        :n_obs => est.n_obs,
        :n_families => est.n_families,
    )
    txt = note === nothing ?
        "Estimated narrow-sense heritability via :$(est.method) (h^2=$(round(est.h2; digits = 3)) +/- $(round(est.se; digits = 3)), n=$(est.n_obs))." :
        String(note)
    return DerivationEvent(
        :parameterize, tgt; inputs = collect(Symbol, inputs), witness, verification,
        error_bound, note = txt,
    )
end

end # module AssistedAdaptationDesignResilienceCoreExt
