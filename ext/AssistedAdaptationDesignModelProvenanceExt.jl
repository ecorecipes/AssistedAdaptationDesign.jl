"""
    AssistedAdaptationDesignModelProvenanceExt

Weak-dependency extension bridging `AssistedAdaptationDesign.jl` and `ModelProvenance.jl`:
converts `HeritabilityEstimate` records (or scoping/proxy heritability intervals) into
machine-auditable `ModelProvenance.LiteratureParameter` entries tagged with evidence grade
(`:empirical`, `:meta_analysis`, `:proxy_taxon`, `:expert_elicitation`, or
`:knowledge_gap`).
"""
module AssistedAdaptationDesignModelProvenanceExt

using AssistedAdaptationDesign: HeritabilityEstimate
using ModelProvenance: LiteratureParameter

function _heritability_to_literature_parameter(
        est::HeritabilityEstimate,
        name::Symbol;
        label::Union{Nothing, AbstractString} = nothing,
        grade::Symbol = :empirical,
        citation_keys::AbstractVector{<:AbstractString} = grade === :knowledge_gap ?
            String[] : String["FocalPhenotypingTrial"],
        source_system::AbstractString = "Focal quantitative-genetic phenotyping trial",
        uncertainty_axis::Symbol = :epistemic,
        transfer_bias_note::AbstractString = "",
        notes::Union{Nothing, AbstractString} = nothing,
        lower::Union{Nothing, Real} = nothing,
        upper::Union{Nothing, Real} = nothing,
    )::LiteratureParameter
    val = clamp(est.h2, 0.0, 1.0)
    raw_lo = lower === nothing ? (isnan(est.ci_lower) ? max(0.0, val - 0.1) : est.ci_lower) :
        Float64(lower)
    raw_hi = upper === nothing ? (isnan(est.ci_upper) ? min(1.0, val + 0.1) : est.ci_upper) :
        Float64(upper)
    lo = min(val, clamp(raw_lo, 0.0, 1.0))
    hi = max(val, clamp(raw_hi, 0.0, 1.0))

    lbl = label === nothing ? "Narrow-sense heritability h^2 ($(name))" : String(label)
    auto_note = "Estimated via :$(est.method) (h^2=$(round(est.h2; digits = 3)), " *
        "SE=$(round(est.se; digits = 3)), n_obs=$(est.n_obs), n_families=$(est.n_families), " *
        "V_A=$(round(est.va; digits = 4)), V_P=$(round(est.vp; digits = 4)))."
    full_note = notes === nothing ? auto_note : String(notes) * " " * auto_note
    return LiteratureParameter(
        name, lbl, val, lo, hi, "dimensionless", grade, citation_keys,
        source_system, full_note;
        uncertainty_axis = uncertainty_axis,
        transfer_bias_note = transfer_bias_note,
    )
end

function _heritability_to_literature_parameter(
        name::Symbol,
        value::Real,
        lower::Real,
        upper::Real;
        label::Union{Nothing, AbstractString} = nothing,
        grade::Symbol = :knowledge_gap,
        citation_keys::AbstractVector{<:AbstractString} = String[],
        source_system::AbstractString = "Unmeasured focal taxon",
        uncertainty_axis::Symbol = :epistemic,
        transfer_bias_note::AbstractString = "",
        notes::AbstractString = "Scoping heritability prior pending empirical phenotyping trial.",
    )::LiteratureParameter
    lbl = label === nothing ? "Narrow-sense heritability h^2 ($(name))" : String(label)
    return LiteratureParameter(
        name, lbl, Float64(value), Float64(lower), Float64(upper),
        "dimensionless", grade, citation_keys, source_system, notes;
        uncertainty_axis = uncertainty_axis,
        transfer_bias_note = transfer_bias_note,
    )
end

end # module AssistedAdaptationDesignModelProvenanceExt
