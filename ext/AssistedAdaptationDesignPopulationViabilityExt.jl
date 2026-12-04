"""
    AssistedAdaptationDesignPopulationViabilityExt

Weak-dependency extension bridging `AssistedAdaptationDesign.jl` and
`PopulationViability.jl`: converts an `AssistedGeneFlowModel` (optionally paired with a
`DMIModel` or `LynchEpistasisModel` for outbreeding depression calibration) into a
`PopulationViability.GeneticRescueSpec`.
"""
module AssistedAdaptationDesignPopulationViabilityExt

using AssistedAdaptationDesign: AssistedGeneFlowModel, DMIModel, LynchEpistasisModel,
    dmi_generation_fitness, hybrid_generation_mean
using PopulationViability: GeneticRescueSpec, LETHAL_EQUIVALENTS_JUVENILE,
    ParametricInbreedingCoupling, StochasticPVAModel

function _derive_outbreeding_penalty(
        agf::AssistedGeneFlowModel,
        dmi_model::Union{Nothing, DMIModel},
        lynch_model::Union{Nothing, LynchEpistasisModel},
    )::Float64
    if dmi_model !== nothing
        w_f2 = dmi_generation_fitness(dmi_model, :F2; exact_two_locus = true)
        return clamp(1.0 - w_f2, 0.0, 0.999)
    elseif lynch_model !== nothing
        midp = 0.5 * (
            hybrid_generation_mean(lynch_model, :P1) +
                hybrid_generation_mean(lynch_model, :P2)
        )
        f2_val = hybrid_generation_mean(lynch_model, :F2)
        if midp > 0.0 && f2_val < midp
            return clamp((midp - f2_val) / midp, 0.0, 0.999)
        end
        return 0.0
    else
        return agf.outbreeding_penalty
    end
end

function _agf_to_genetic_rescue_spec(
        agf::AssistedGeneFlowModel,
        demography::StochasticPVAModel;
        n0 = agf.N0,
        dmi_model::Union{Nothing, DMIModel} = nothing,
        lynch_model::Union{Nothing, LynchEpistasisModel} = nothing,
        lethal_equivalents_survival::Union{Nothing, Real} = nothing,
        lethal_equivalents_fecundity::Real = 0.0,
        generation_length::Real = 1.0,
        initial_inbreeding::Real = 0.0,
        purging_rate::Real = 0.0,
        horizon::Integer = agf.n_generations,
        n_reps::Integer = 500,
        quasi_extinction_threshold::Real = agf.extinction_threshold,
        recovery_threshold::Union{Nothing, Real} = nothing,
        pulse_size::Union{Nothing, Real} = nothing,
        migrant_times::AbstractVector{<:Integer} = Int[],
        frequency::Integer = 1,
        start_time::Integer = 1,
        trigger_n::Real = 0.0,
        trigger_f::Real = 1.0,
        cooldown::Integer = 1,
        max_events::Integer = horizon,
        migrant_stage::Integer = size(demography.U, 1),
        outbreeding_penalty::Union{Nothing, Real} = nothing,
        affected_survival_stages = nothing,
        conf::Real = 0.95,
    )
    b_surv = lethal_equivalents_survival === nothing ? LETHAL_EQUIVALENTS_JUVENILE :
        Float64(lethal_equivalents_survival)
    coupling = ParametricInbreedingCoupling(;
        lethal_equivalents_survival = b_surv,
        lethal_equivalents_fecundity = Float64(lethal_equivalents_fecundity),
        ne_nc_ratio = agf.ne_nc_ratio,
        generation_length = Float64(generation_length),
        initial_inbreeding = Float64(initial_inbreeding),
        purging_rate = Float64(purging_rate),
        affected_survival_stages = affected_survival_stages,
    )
    total_n0 = n0 isa AbstractVector ? Float64(sum(n0)) : Float64(n0)
    ps = pulse_size === nothing ? max(0.0, agf.migration_rate * total_n0) : Float64(pulse_size)
    out_pen = outbreeding_penalty === nothing ?
        _derive_outbreeding_penalty(agf, dmi_model, lynch_model) :
        Float64(outbreeding_penalty)
    return GeneticRescueSpec(
        demography;
        genetics = coupling,
        n0 = n0,
        horizon = horizon,
        n_reps = n_reps,
        quasi_extinction_threshold = quasi_extinction_threshold,
        recovery_threshold = recovery_threshold,
        pulse_size = ps,
        migrant_times = migrant_times,
        frequency = frequency,
        start_time = start_time,
        trigger_n = trigger_n,
        trigger_f = trigger_f,
        cooldown = cooldown,
        max_events = max_events,
        migrant_stage = migrant_stage,
        outbreeding_penalty = out_pen,
        affected_survival_stages = affected_survival_stages,
        conf = conf,
    )
end

end # module AssistedAdaptationDesignPopulationViabilityExt
