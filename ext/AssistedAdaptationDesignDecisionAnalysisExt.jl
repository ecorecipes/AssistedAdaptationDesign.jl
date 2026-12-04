"""
    AssistedAdaptationDesignDecisionAnalysisExt

Weak-dependency extension bridging `AssistedAdaptationDesign.jl` and `DecisionAnalysis.jl`:
provides `PhenotypingStudy <: DecisionAnalysis.AbstractStudyDesign` with exact minimal
sufficient-statistic simulation (`simulate_study`) and exact log-likelihood
(`study_loglikelihood`) for paternal half-sib and midparent–offspring heritability trials,
plus `phenotyping_enbs_curve` for EVSI/ENBS sample-size optimisation across family counts.
"""
module AssistedAdaptationDesignDecisionAnalysisExt

using AssistedAdaptationDesign: AdaptationDomainError
using DecisionAnalysis: DecisionAnalysis, AbstractRegression, AbstractStudyDesign,
    DecisionProblem, ImportanceSampling, SplineRegression, SummaryStatistics, VOIEstimate,
    enbs_curve, evpi, evsi, optimal_sample_size
using Distributions: Chisq
using Random: AbstractRNG

"""
    PhenotypingStudy <: DecisionAnalysis.AbstractStudyDesign

Study design representing a quantitative-genetic phenotyping trial to estimate narrow-sense
heritability ``h^2`` (named by `parameter` in a `DecisionAnalysis.SampleBelief`):

- `design = :half_sib`: `n_families` paternal half-sib families × `offspring_per_family`
  offspring per sire. When `known_vp = false` (default), simulates the exact scale-invariant
  sufficient statistic `log_f_ratio = log(MS_S / MS_W)` with exact ``F``-ratio
  log-likelihood independent of nuisance phenotypic mean and variance. When `known_vp = true`,
  uses the exact bivariate Gamma sufficient statistics `(ms_s, ms_w)`.
- `design = :parent_offspring`: `n_families` midparent–offspring families averaging
  `offspring_per_family` offspring per midparent pair, simulating `(h2_hat, sxx, sse)` with
  exact conditional Gaussian–chi-squared log-likelihood.
"""
struct PhenotypingStudy <: AbstractStudyDesign
    parameter::Symbol
    n_families::Int
    offspring_per_family::Int
    design::Symbol
    phenotypic_sd::Float64
    known_vp::Bool
    cost::Float64

    function PhenotypingStudy(
            parameter::Symbol = :h2;
            n_families::Integer = 20,
            offspring_per_family::Integer = 10,
            design::Symbol = :half_sib,
            phenotypic_sd::Real = 1.0,
            known_vp::Bool = false,
            cost::Real = 0.0,
        )
        design in (:half_sib, :parent_offspring) || throw(
            AdaptationDomainError(
                :design, design,
                "PhenotypingStudy design must be :half_sib or :parent_offspring",
            ),
        )
        S = Int(n_families)
        n = Int(offspring_per_family)
        S >= 3 || throw(AdaptationDomainError(:n_families, n_families, "must be >= 3"))
        if design === :half_sib
            n >= 2 || throw(
                AdaptationDomainError(
                    :offspring_per_family, offspring_per_family,
                    "half-sib study requires offspring_per_family >= 2",
                ),
            )
        else
            n >= 1 || throw(
                AdaptationDomainError(
                    :offspring_per_family, offspring_per_family,
                    "parent-offspring study requires offspring_per_family >= 1",
                ),
            )
        end
        sd = Float64(phenotypic_sd)
        (isfinite(sd) && sd > 0.0) ||
            throw(AdaptationDomainError(:phenotypic_sd, phenotypic_sd, "must be finite and > 0"))
        cf = Float64(cost)
        (isfinite(cf) && cf >= 0.0) ||
            throw(AdaptationDomainError(:cost, cost, "must be finite and >= 0"))
        return new(parameter, S, n, design, sd, known_vp, cf)
    end
end

function _extract_h2(θ, param::Symbol)::Float64
    haskey(θ, param) || throw(ArgumentError("the draw has no parameter $param"))
    v = Float64(getproperty(θ, param))
    (isfinite(v) && 0.0 <= v <= 1.0) ||
        throw(ArgumentError("heritability parameter $param must lie in [0, 1], got $v"))
    return v
end

function DecisionAnalysis.simulate_study(rng::AbstractRNG, s::PhenotypingStudy, θ)
    h2 = _extract_h2(θ, s.parameter)
    S = s.n_families
    n = s.offspring_per_family
    vp = s.phenotypic_sd * s.phenotypic_sd

    if s.design === :half_sib
        df_s = S - 1
        df_w = S * (n - 1)
        t = 0.25 * h2
        tau_s = vp * (1.0 + (n - 1.0) * t)
        tau_w = vp * (1.0 - t)
        ms_s = (tau_s / df_s) * rand(rng, Chisq(df_s))
        ms_w = (tau_w / df_w) * rand(rng, Chisq(df_w))
        if s.known_vp
            return (; ms_s = ms_s, ms_w = ms_w)
        else
            return (; log_f_ratio = log(max(ms_s, 1.0e-300) / max(ms_w, 1.0e-300)))
        end
    else
        # Exact sufficient statistics for midparent-offspring regression with n offspring averaged
        # Var(midparent) = vp / 2; Var(offspring_mean | midparent) = vp * (0.5*h2*(1-h2) + (1 - 0.5*h2)/n)
        var_eps = max(1.0e-12, vp * (0.5 * h2 * (1.0 - h2) + (1.0 - 0.5 * h2) / n))
        sxx = 0.5 * vp * rand(rng, Chisq(S - 1))
        h2_hat = h2 + sqrt(var_eps / sxx) * randn(rng)
        sse = var_eps * rand(rng, Chisq(S - 2))
        return (; h2_hat = h2_hat, sxx = sxx, sse = sse)
    end
end

function DecisionAnalysis.study_loglikelihood(s::PhenotypingStudy, data, θ)::Float64
    h2 = _extract_h2(θ, s.parameter)
    S = s.n_families
    n = s.offspring_per_family
    vp = s.phenotypic_sd * s.phenotypic_sd

    if s.design === :half_sib
        df_s = Float64(S - 1)
        df_w = Float64(S * (n - 1))
        t = 0.25 * h2
        if s.known_vp
            tau_s = vp * (1.0 + (n - 1.0) * t)
            tau_w = vp * (1.0 - t)
            ms_s = Float64(data.ms_s)
            ms_w = Float64(data.ms_w)
            return -0.5 * df_s * (log(tau_s) + ms_s / tau_s) -
                0.5 * df_w * (log(tau_w) + ms_w / tau_w)
        else
            # Exact scale-invariant marginal F-ratio log-likelihood up to data-only constants
            f_ratio = exp(Float64(data.log_f_ratio))
            rho = (1.0 + (n - 1.0) * t) / (1.0 - t)
            return -0.5 * df_s * log(rho) -
                0.5 * (df_s + df_w) * log(df_w + df_s * (f_ratio / rho))
        end
    else
        var_eps = max(1.0e-12, vp * (0.5 * h2 * (1.0 - h2) + (1.0 - 0.5 * h2) / n))
        h2_hat = Float64(data.h2_hat)
        sxx = Float64(data.sxx)
        sse = Float64(data.sse)
        return -0.5 * (S - 1.0) * log(var_eps) -
            (sxx * (h2_hat - h2)^2 + sse) / (2.0 * var_eps)
    end
end

function _phenotyping_study(
        parameter::Symbol = :h2;
        n_families::Integer = 20,
        offspring_per_family::Integer = 10,
        design::Symbol = :half_sib,
        phenotypic_sd::Real = 1.0,
        known_vp::Bool = false,
        cost::Real = 0.0,
    )::PhenotypingStudy
    return PhenotypingStudy(
        parameter; n_families, offspring_per_family, design, phenotypic_sd, known_vp, cost,
    )
end

function _phenotyping_enbs_curve(
        problem::DecisionProblem,
        parameter::Symbol = :h2;
        family_counts::AbstractVector{<:Integer} = Int[5, 10, 15, 20, 30, 50],
        offspring_per_family::Integer = 10,
        design::Symbol = :half_sib,
        setup_cost = 0.0,
        per_family_cost = 0.0,
        population::Real = 1.0,
        horizon = nothing,
        discount::Real = 0.0,
        method::Symbol = :importance_sampling,
        seed::Integer = 1,
        datasets::Union{Nothing, Integer} = nothing,
        regression::AbstractRegression = SplineRegression(),
        phenotypic_sd::Real = 1.0,
        known_vp::Bool = false,
        near::Real = 0.05,
    )
    method in (:importance_sampling, :summary_statistics) || throw(
        AdaptationDomainError(
            :method, method,
            "method must be :importance_sampling or :summary_statistics",
        ),
    )
    isempty(family_counts) &&
        throw(AdaptationDomainError(:family_counts, family_counts, "must be non-empty"))
    fams = Int[Int(k) for k in family_counts]
    estimates = Vector{VOIEstimate}(undef, length(fams))
    for (idx, S) in enumerate(fams)
        st = PhenotypingStudy(
            parameter;
            n_families = S,
            offspring_per_family = offspring_per_family,
            design = design,
            phenotypic_sd = phenotypic_sd,
            known_vp = known_vp,
        )
        ev_seed = Int(seed) + idx - 1
        study_obj = if method === :importance_sampling
            ImportanceSampling(problem, st; seed = ev_seed, datasets)
        else
            SummaryStatistics(problem, st; seed = ev_seed, regression)
        end
        estimates[idx] = evsi(problem, study_obj)
    end
    curve = enbs_curve(
        estimates;
        n = fams,
        setup_cost = setup_cost,
        per_sample_cost = per_family_cost,
        population = population,
        horizon = horizon,
        discount = discount,
    )
    opt = optimal_sample_size(curve; near)
    evpi_val = evpi(problem)
    return (; curve, estimates, optimal = opt, evpi = evpi_val)
end

end # module AssistedAdaptationDesignDecisionAnalysisExt
