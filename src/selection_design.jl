# Multi-trait selective breeding, Smith-Hazel & Kempthorne-Nordskog restricted indices,
# exact multivariate Bulmer (1971) gametic-phase disequilibrium variance erosion,
# finite-Ne drift erosion, genomic prediction transfer, and Falconer (1952) G x E transfer.

# ==============================================================================
# 1. Truncation Selection Intensity, Bulmer Equilibrium, and G x E Transfer
# ==============================================================================

"""
    truncation_selection_intensity(p::Real) -> NamedTuple

Compute exact Gaussian upper-tail truncation selection quantities for selected proportion
`p ∈ (0, 1)`:

- `proportion`: selected fraction ``p``,
- `threshold`: truncation threshold ``x_p = \\Phi^{-1}(1 - p)``,
- `intensity`: selection intensity ``i = \\phi(x_p) / p``,
- `variance_reduction`: exact Pearson (1903) / Bulmer (1971) variance reduction factor
  ``k = i (i - x_p) \\in (0, 1)``, so that the selected phenotypic variance satisfies
  ``\\operatorname{Var}(Z \\mid Z > x_p) = 1 - k``.
"""
function truncation_selection_intensity(p::Real)
    pf = _check_unit_open(p, :p)
    stdnorm = Normal(0.0, 1.0)
    xp = quantile(stdnorm, 1.0 - pf)
    i_val = pdf(stdnorm, xp) / pf
    k_val = clamp(i_val * (i_val - xp), 0.0, 1.0 - 1.0e-15)
    return (;
        proportion = pf,
        threshold = xp,
        intensity = i_val,
        variance_reduction = k_val,
    )
end

# Invert i(p) = phi(Phi^{-1}(1 - p)) / p via safeguarded bisection on x_p = Phi^{-1}(1 - p).
function _invert_selection_intensity(i_target::Float64)
    stdnorm = Normal(0.0, 1.0)
    # As x -> -Inf, i(x) -> 0+; as x -> +Inf, i(x) ~ x + 1/x -> +Inf.
    lo = -8.0
    hi = max(8.0, i_target + 2.0)
    f(x) = pdf(stdnorm, x) / ccdf(stdnorm, x) - i_target
    while f(lo) > 0.0
        lo *= 2.0
    end
    while f(hi) < 0.0
        hi *= 2.0
    end
    for _ in 1:120
        mid = 0.5 * (lo + hi)
        if f(mid) < 0.0
            lo = mid
        else
            hi = mid
        end
        abs(hi - lo) <= 1.0e-13 && break
    end
    xp = 0.5 * (lo + hi)
    pf = clamp(ccdf(stdnorm, xp), 1.0e-15, 1.0 - 1.0e-15)
    i_val = pdf(stdnorm, xp) / pf
    k_val = clamp(i_val * (i_val - xp), 0.0, 1.0 - 1.0e-15)
    return (;
        proportion = pf,
        threshold = xp,
        intensity = i_val,
        variance_reduction = k_val,
    )
end

"""
    bulmer_equilibrium_variance(va0::Real, ve::Real, k::Real) -> NamedTuple

Solve the exact single-trait Bulmer (1971) asymptotic equilibrium additive genetic variance
under sustained truncation selection with variance-reduction factor ``k = i(i - x_p) \\in [0, 1)``
and infinite effective population size (zero drift):

```math
d^* = -k h_*^2 V_{A,*}, \\qquad
V_{A,*} = V_{A,0} + d^* = V_{A,0} - k \\frac{V_{A,*}^2}{V_{A,*} + V_E}.
```

Returns `(; va_eq, vp_eq, h2_eq, disequilibrium, variance_ratio)` where
`variance_ratio = va_eq / va0`.
"""
function bulmer_equilibrium_variance(va0::Real, ve::Real, k::Real)
    va = _check_nonnegative(va0, :va0)
    vef = _check_nonnegative(ve, :ve)
    kf = _check_nonnegative(k, :k)
    kf < 1.0 || throw(AdaptationDomainError(:k, k, "Bulmer variance reduction k must lie in [0, 1)"))
    if va == 0.0
        return (;
            va_eq = 0.0,
            vp_eq = vef,
            h2_eq = 0.0,
            disequilibrium = 0.0,
            variance_ratio = 1.0,
        )
    end
    if vef == 0.0
        va_eq = va / (1.0 + kf)
        return (;
            va_eq = va_eq,
            vp_eq = va_eq,
            h2_eq = 1.0,
            disequilibrium = va_eq - va,
            variance_ratio = va_eq / va,
        )
    end
    # Solve (1 + k) V_A^2 + (V_E - V_A0) V_A - V_A0 V_E = 0
    a_coef = 1.0 + kf
    b_coef = vef - va
    c_coef = -va * vef
    disc = max(0.0, b_coef * b_coef - 4.0 * a_coef * c_coef)
    va_eq = (-b_coef + sqrt(disc)) / (2.0 * a_coef)
    vp_eq = va_eq + vef
    h2_eq = vp_eq > 0.0 ? va_eq / vp_eq : 0.0
    return (;
        va_eq = va_eq,
        vp_eq = vp_eq,
        h2_eq = h2_eq,
        disequilibrium = va_eq - va,
        variance_ratio = va_eq / va,
    )
end

"""
    gxe_correlated_response(R_lab::Real, r_G::Real, h2_lab::Real, h2_wild::Real;
                            sd_ratio = 1.0) -> Float64
    gxe_correlated_response(R_lab::AbstractVector, r_G, h2_lab::AbstractVector,
                            h2_wild::AbstractVector;
                            sd_ratio = ones(length(R_lab))) -> Vector{Float64}

Compute the exact Falconer (1952) correlated evolutionary response in the wild target
environment resulting from direct selection response `R_lab` in a captive, hatchery, or
glasshouse environment:

```math
R_{\\text{wild}} = r_G \\sqrt{\\frac{h^2_{\\text{wild}}}{h^2_{\\text{lab}}}}
\\frac{\\sigma_{P,\\text{wild}}}{\\sigma_{P,\\text{lab}}} R_{\\text{lab}}.
```

In the multivariate form, `r_G` may be a scalar, a vector of per-trait cross-environment
genetic correlations, or an ``m \\times m`` cross-environment genetic correlation matrix.
"""
function gxe_correlated_response(
        R_lab::Real, r_G::Real, h2_lab::Real, h2_wild::Real;
        sd_ratio::Real = 1.0,
    )::Float64
    rl = _check_finite(R_lab, :R_lab)
    rg = _check_correlation(r_G, :r_G)
    hl = _check_positive(h2_lab, :h2_lab)
    hl <= 1.0 || throw(AdaptationDomainError(:h2_lab, h2_lab, "heritability must lie in (0, 1]"))
    hw = _check_probability(h2_wild, :h2_wild)
    sr = _check_positive(sd_ratio, :sd_ratio)
    return rg * sqrt(hw / hl) * sr * rl
end

function gxe_correlated_response(
        R_lab::AbstractVector{<:Real},
        r_G::Union{Real, AbstractVector{<:Real}, AbstractMatrix{<:Real}},
        h2_lab::AbstractVector{<:Real},
        h2_wild::AbstractVector{<:Real};
        sd_ratio::Union{Real, AbstractVector{<:Real}} = 1.0,
    )::Vector{Float64}
    m = length(R_lab)
    m >= 1 || throw(AdaptationDomainError(:R_lab, R_lab, "must be non-empty"))
    length(h2_lab) == m || throw(DimensionMismatch("h2_lab length must match R_lab ($m)"))
    length(h2_wild) == m || throw(DimensionMismatch("h2_wild length must match R_lab ($m)"))
    rl = Float64[_check_finite(x, :R_lab) for x in R_lab]
    sr_vec = sd_ratio isa Real ? fill(_check_positive(sd_ratio, :sd_ratio), m) :
        begin
            length(sd_ratio) == m ||
            throw(DimensionMismatch("sd_ratio length must match R_lab ($m)"))
            Float64[_check_positive(x, :sd_ratio) for x in sd_ratio]
        end
    scale = Vector{Float64}(undef, m)
    for j in 1:m
        hl = _check_positive(h2_lab[j], :h2_lab)
        hl <= 1.0 || throw(AdaptationDomainError(:h2_lab, h2_lab[j], "heritability must lie in (0, 1]"))
        hw = _check_probability(h2_wild[j], :h2_wild)
        scale[j] = sqrt(hw / hl) * sr_vec[j]
    end
    Rmat = _normalize_r_G_matrix(r_G, m)
    return scale .* (Rmat * rl)
end

function _normalize_r_G_matrix(r_G::Real, m::Int)::Matrix{Float64}
    rg = _check_correlation(r_G, :r_G_wild)
    return Matrix{Float64}(rg * I, m, m)
end

function _normalize_r_G_matrix(r_G::AbstractVector{<:Real}, m::Int)::Matrix{Float64}
    length(r_G) == m ||
        throw(DimensionMismatch("r_G_wild length ($(length(r_G))) must match trait dimension ($m)"))
    M = zeros(Float64, m, m)
    for j in 1:m
        M[j, j] = _check_correlation(r_G[j], :r_G_wild)
    end
    return M
end

function _normalize_r_G_matrix(r_G::AbstractMatrix{<:Real}, m::Int)::Matrix{Float64}
    size(r_G) == (m, m) ||
        throw(DimensionMismatch("r_G_wild matrix size $(size(r_G)) must be ($m, $m)"))
    M = Matrix{Float64}(r_G)
    for x in M
        _check_correlation(x, :r_G_wild)
    end
    return M
end

# ==============================================================================
# 2. Smith-Hazel & Kempthorne-Nordskog Restricted Selection Index
# ==============================================================================

"""
    SelectionIndexResult

Result of [`smith_hazel_index`](@ref), encapsulating the optimal Smith (1936) / Hazel (1943)
selection index weights ``\\mathbf{b}`` (optionally subject to Kempthorne & Nordskog 1959
zero-change constraints ``\\mathbf{C}^\\top \\mathbf{G} \\mathbf{b} = \\mathbf{0}``).

# Fields
- `weights::Vector{Float64}`: optimal index coefficients ``\\mathbf{b}``.
- `economic_weights::Vector{Float64}`: aggregate-genotype economic weights ``\\mathbf{a}``.
- `index_variance::Float64`: index phenotypic variance ``\\sigma_I^2 = \\mathbf{b}^\\top \\mathbf{P} \\mathbf{b}``.
- `breeding_value_variance::Float64`: aggregate breeding value variance
  ``\\sigma_H^2 = \\mathbf{a}^\\top \\mathbf{G} \\mathbf{a}``.
- `accuracy::Float64`: correlation between index and aggregate breeding value
  ``r_{IH} = (\\mathbf{b}^\\top \\mathbf{G} \\mathbf{a}) / (\\sigma_I \\sigma_H)``.
- `expected_unit_response::Vector{Float64}`: expected per-trait genetic change per unit
  selection intensity ``\\Delta \\bar{\\mathbf{z}} / i = \\mathbf{G} \\mathbf{b} / \\sigma_I``.
- `expected_aggregate_gain::Float64`: expected aggregate-genotype gain per unit intensity
  ``\\Delta H / i = \\mathbf{a}^\\top \\mathbf{G} \\mathbf{b} / \\sigma_I``.
- `restricted_traits::Vector{Int}`: trait indices constrained to zero expected response.
- `constraint_matrix::Union{Nothing, Matrix{Float64}}`: full constraint matrix ``\\mathbf{C}``
  if restricted selection was requested.
"""
struct SelectionIndexResult
    weights::Vector{Float64}
    economic_weights::Vector{Float64}
    index_variance::Float64
    breeding_value_variance::Float64
    accuracy::Float64
    expected_unit_response::Vector{Float64}
    expected_aggregate_gain::Float64
    restricted_traits::Vector{Int}
    constraint_matrix::Union{Nothing, Matrix{Float64}}
end

"""
    smith_hazel_index(G::AbstractMatrix, P::AbstractMatrix,
                      economic_weights::AbstractVector;
                      restricted_traits = Int[],
                      constraint_matrix = nothing) -> SelectionIndexResult

Compute the optimal multi-trait Smith (1936) / Hazel (1943) selection index
``\\mathbf{b} = \\mathbf{P}^{-1} \\mathbf{G} \\mathbf{a}`` maximising expected aggregate
genetic gain ``\\Delta H = \\mathbf{a}^\\top \\Delta \\bar{\\mathbf{z}}``.

When `restricted_traits` (indices of traits held at zero correlated response) or an explicit
``m \\times r`` `constraint_matrix` ``\\mathbf{C}`` is supplied, computes the exact
Kempthorne & Nordskog (1959) restricted selection index satisfying
``\\mathbf{C}^\\top \\mathbf{G} \\mathbf{b}^* = \\mathbf{0}``:

```math
\\mathbf{b}^* = \\left[\\mathbf{I} - \\mathbf{P}^{-1} \\mathbf{M}
(\\mathbf{M}^\\top \\mathbf{P}^{-1} \\mathbf{M})^{-1} \\mathbf{M}^\\top\\right]
\\mathbf{P}^{-1} \\mathbf{G} \\mathbf{a},
\\qquad \\mathbf{M} = \\mathbf{G} \\mathbf{C}.
```
"""
function smith_hazel_index(
        G::AbstractMatrix{<:Real},
        P::AbstractMatrix{<:Real},
        economic_weights::AbstractVector{<:Real};
        restricted_traits::AbstractVector{<:Integer} = Int[],
        constraint_matrix::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
    )::SelectionIndexResult
    G_mat = _validate_psd_matrix(G, :G)
    P_mat = _validate_spd_matrix(P, :P)
    m = size(G_mat, 1)
    size(P_mat, 1) == m ||
        throw(DimensionMismatch("P size $(size(P_mat)) must match G size ($m, $m)"))
    # Ensure P - G is positive semidefinite (non-negative environmental covariance)
    _validate_psd_matrix(P_mat .- G_mat, :E_covariance)
    a = Float64[_check_finite(x, :economic_weights) for x in economic_weights]
    length(a) == m ||
        throw(DimensionMismatch("economic_weights length ($(length(a))) must match G size ($m)"))

    P_fact = cholesky(Symmetric(P_mat))
    b_uncon = P_fact \ (G_mat * a)

    r_traits = Int[Int(t) for t in restricted_traits]
    if !isempty(r_traits) && constraint_matrix !== nothing
        throw(
            AdaptationDomainError(
                :constraint_matrix, constraint_matrix,
                "supply either `restricted_traits` or `constraint_matrix`, not both",
            ),
        )
    end

    C_mat = if constraint_matrix !== nothing
        size(constraint_matrix, 1) == m || throw(
            DimensionMismatch(
                "constraint_matrix must have $m rows, got $(size(constraint_matrix))",
            ),
        )
        size(constraint_matrix, 2) >= 1 || throw(
            AdaptationDomainError(
                :constraint_matrix, constraint_matrix,
                "constraint_matrix must have at least 1 column",
            ),
        )
        all(isfinite, constraint_matrix) ||
            throw(AdaptationDomainError(:constraint_matrix, constraint_matrix, "entries must be finite"))
        Matrix{Float64}(constraint_matrix)
    elseif !isempty(r_traits)
        all(t -> 1 <= t <= m, r_traits) || throw(
            AdaptationDomainError(
                :restricted_traits, r_traits,
                "restricted trait indices must lie in 1:$m",
            ),
        )
        allunique(r_traits) || throw(
            AdaptationDomainError(
                :restricted_traits, r_traits,
                "restricted trait indices must be unique",
            ),
        )
        C = zeros(Float64, m, length(r_traits))
        for (col, t) in enumerate(r_traits)
            C[t, col] = 1.0
        end
        C
    else
        nothing
    end

    b = if C_mat === nothing
        b_uncon
    else
        M = G_mat * C_mat
        PinvM = P_fact \ M
        Gram = Symmetric(0.5 .* (transpose(M) * PinvM .+ transpose(transpose(M) * PinvM)))
        gram_min = eigmin(Gram)
        gram_min > 1.0e-12 || throw(
            AdaptationDomainError(
                :constraint_matrix, gram_min,
                "restricted-index constraints are rank-deficient or lie in nullspace of G (min eig = $gram_min)",
            ),
        )
        b_uncon .- PinvM * (cholesky(Gram) \ (transpose(M) * b_uncon))
    end

    var_I = max(0.0, dot(b, P_mat * b))
    var_H = max(0.0, dot(a, G_mat * a))
    cov_IH = dot(b, G_mat * a)
    sd_I = sqrt(var_I)
    sd_H = sqrt(var_H)
    acc = (sd_I > 0.0 && sd_H > 0.0) ? clamp(cov_IH / (sd_I * sd_H), -1.0, 1.0) : 0.0
    unit_resp = sd_I > 0.0 ? (G_mat * b) ./ sd_I : zeros(Float64, m)
    agg_gain = sd_I > 0.0 ? cov_IH / sd_I : 0.0

    return SelectionIndexResult(
        b, a, var_I, var_H, acc, unit_resp, agg_gain, r_traits, C_mat,
    )
end

# ==============================================================================
# 3. SelectionProgramme & Multivariate Bulmer + Drift + G x E Simulation
# ==============================================================================

"""
    SelectionProgramme(G, P; trait_names = nothing, index_weights = nothing,
                       economic_weights = nothing, restricted_traits = Int[],
                       selection_differential = nothing,
                       truncation_fraction = nothing, selection_intensity = nothing,
                       variance_reduction_k = nothing, n_generations = 10,
                       ne = Inf, ploidy = 2, bulmer = true,
                       r_G_wild = nothing, wild_h2_ratio = 1.0,
                       wild_sd_ratio = 1.0, fst_transfer = 0.0,
                       gp_decay_rate = 2.5, genomic_accuracy = nothing,
                       target_traits = nothing)
    SelectionProgramme(spec::EffectivePopulationSize.GeneticCovarianceSpec; kwargs...)

Specification of a multi-generation quantitative-genetic selective-breeding programme with:

- symmetric positive-semidefinite additive covariance ``\\mathbf{G}_0`` and strictly
  positive-definite phenotypic covariance ``\\mathbf{P}_0`` (requiring
  ``\\mathbf{E} = \\mathbf{P}_0 - \\mathbf{G}_0 \\succeq 0``),
- selection via either a linear selection index ``I = \\mathbf{b}^\\top \\mathbf{z}``
  (specified via `index_weights` or derived optimally via [`smith_hazel_index`](@ref) from
  `economic_weights` and optional `restricted_traits`) under truncation proportion `p` or
  selection intensity `i`, OR a fixed selection differential vector `S`,
- exact multivariate Bulmer (1971) / Tallis (1987) gametic-phase disequilibrium recursion
  (`bulmer = true`),
- finite-``N_e`` genetic drift variance erosion ``1 - 1 / (\\text{ploidy} \\cdot N_e)``,
- optional genomic-prediction cross-population transfer attenuation via
  `EffectivePopulationSize.gp_transfer_accuracy(genomic_accuracy, fst_transfer; decay_rate = gp_decay_rate)`,
- optional Falconer (1952) captive/glasshouse-to-wild ``G \\times E`` correlated response
  (`r_G_wild`, `wild_h2_ratio`, `wild_sd_ratio`), and explicit tracking of pleiotropic
  correlated load on `non_target_traits`.
"""
struct SelectionProgramme
    G::Matrix{Float64}
    P::Matrix{Float64}
    trait_names::Vector{Symbol}
    selection_mode::Symbol
    index_weights::Vector{Float64}
    selection_differential::Union{Nothing, Vector{Float64}}
    truncation_fraction::Float64
    selection_intensity::Float64
    variance_reduction_k::Float64
    n_generations::Int
    ne::Float64
    ploidy::Int
    bulmer::Bool
    r_G_wild::Union{Nothing, Matrix{Float64}}
    wild_h2_ratio::Vector{Float64}
    wild_sd_ratio::Vector{Float64}
    fst_transfer::Float64
    gp_decay_rate::Float64
    genomic_accuracy::Union{Nothing, Float64}
    target_traits::Vector{Int}
    non_target_traits::Vector{Int}
end

function SelectionProgramme(
        G::AbstractMatrix{<:Real},
        P::AbstractMatrix{<:Real};
        trait_names::Union{Nothing, AbstractVector{<:Union{Symbol, AbstractString}}} = nothing,
        index_weights::Union{Nothing, AbstractVector{<:Real}} = nothing,
        economic_weights::Union{Nothing, AbstractVector{<:Real}} = nothing,
        restricted_traits::AbstractVector{<:Integer} = Int[],
        selection_differential::Union{Nothing, AbstractVector{<:Real}} = nothing,
        truncation_fraction::Union{Nothing, Real} = nothing,
        selection_intensity::Union{Nothing, Real} = nothing,
        variance_reduction_k::Union{Nothing, Real} = nothing,
        n_generations::Integer = 10,
        ne::Real = Inf,
        ploidy::Integer = 2,
        bulmer::Bool = true,
        r_G_wild::Union{Nothing, Real, AbstractVector{<:Real}, AbstractMatrix{<:Real}} = nothing,
        wild_h2_ratio::Union{Real, AbstractVector{<:Real}} = 1.0,
        wild_sd_ratio::Union{Real, AbstractVector{<:Real}} = 1.0,
        fst_transfer::Real = 0.0,
        gp_decay_rate::Real = 2.5,
        genomic_accuracy::Union{Nothing, Real} = nothing,
        target_traits::Union{Nothing, AbstractVector{<:Integer}} = nothing,
    )
    G_mat = _validate_psd_matrix(G, :G)
    P_mat = _validate_spd_matrix(P, :P)
    m = size(G_mat, 1)
    size(P_mat, 1) == m ||
        throw(DimensionMismatch("P size $(size(P_mat)) must match G size ($m, $m)"))
    _validate_psd_matrix(P_mat .- G_mat, :E_covariance)

    t_names = if trait_names === nothing
        [Symbol("trait_$j") for j in 1:m]
    else
        length(trait_names) == m ||
            throw(DimensionMismatch("trait_names length ($(length(trait_names))) must match trait dimension ($m)"))
        Symbol[Symbol(nm) for nm in trait_names]
    end

    ng = Int(n_generations)
    ng >= 1 || throw(AdaptationDomainError(:n_generations, n_generations, "must be >= 1"))
    nef = _check_positive_or_inf(ne, :ne)
    pl = _check_ploidy(ploidy)
    if isfinite(nef) && (1.0 - 1.0 / (pl * nef)) < 0.0
        throw(AdaptationDomainError(:ne, ne, "ne is too small for ploidy = $pl"))
    end

    fst = _check_probability(fst_transfer, :fst_transfer)
    decay = _check_nonnegative(gp_decay_rate, :gp_decay_rate)
    gp_acc = genomic_accuracy === nothing ? nothing :
        begin
            r = _check_probability(genomic_accuracy, :genomic_accuracy)
            r > 0.0 || throw(AdaptationDomainError(:genomic_accuracy, genomic_accuracy, "must lie in (0, 1]"))
            r
        end

    # Resolve selection mode, weights/differential, intensity, and Bulmer k
    if selection_differential !== nothing
        (index_weights === nothing && economic_weights === nothing) || throw(
            AdaptationDomainError(
                :selection_differential, selection_differential,
                "cannot combine `selection_differential` with `index_weights` or `economic_weights`",
            ),
        )
        S_vec = Float64[_check_finite(x, :selection_differential) for x in selection_differential]
        length(S_vec) == m ||
            throw(DimensionMismatch("selection_differential length ($(length(S_vec))) must match trait dimension ($m)"))
        sel_mode = :differential
        b_vec = cholesky(Symmetric(P_mat)) \ S_vec
        # Infer implied intensity from S' P^{-1} S if not explicitly provided
        i_implied = sqrt(max(0.0, dot(S_vec, b_vec)))
        if truncation_fraction !== nothing
            tinfo = truncation_selection_intensity(truncation_fraction)
            p_val, i_val, k_val = tinfo.proportion, tinfo.intensity, tinfo.variance_reduction
        elseif selection_intensity !== nothing
            i_req = _check_positive(selection_intensity, :selection_intensity)
            tinfo = _invert_selection_intensity(i_req)
            p_val, i_val, k_val = tinfo.proportion, tinfo.intensity, tinfo.variance_reduction
        elseif i_implied > 0.0
            tinfo = _invert_selection_intensity(i_implied)
            p_val, i_val, k_val = tinfo.proportion, i_implied, tinfo.variance_reduction
        else
            p_val, i_val, k_val = 1.0, 0.0, 0.0
        end
        if variance_reduction_k !== nothing
            k_val = _check_nonnegative(variance_reduction_k, :variance_reduction_k)
            k_val < 1.0 || throw(AdaptationDomainError(:variance_reduction_k, k_val, "must lie in [0, 1)"))
        end
    else
        sel_mode = :truncation_index
        S_vec = nothing
        b_vec = if index_weights !== nothing && economic_weights !== nothing
            throw(
                AdaptationDomainError(
                    :index_weights, index_weights,
                    "supply either `index_weights` or `economic_weights`, not both",
                ),
            )
        elseif economic_weights !== nothing
            smith_hazel_index(G_mat, P_mat, economic_weights; restricted_traits).weights
        elseif index_weights !== nothing
            bv = Float64[_check_finite(x, :index_weights) for x in index_weights]
            length(bv) == m ||
                throw(DimensionMismatch("index_weights length ($(length(bv))) must match trait dimension ($m)"))
            bv
        else
            bv = zeros(Float64, m)
            bv[1] = 1.0
            bv
        end
        dot(b_vec, P_mat * b_vec) > 0.0 ||
            throw(AdaptationDomainError(:index_weights, b_vec, "index weights must be non-zero"))
        if truncation_fraction !== nothing && selection_intensity !== nothing
            throw(
                AdaptationDomainError(
                    :selection_intensity, selection_intensity,
                    "supply either `truncation_fraction` or `selection_intensity`, not both",
                ),
            )
        elseif selection_intensity !== nothing
            i_req = _check_positive(selection_intensity, :selection_intensity)
            tinfo = _invert_selection_intensity(i_req)
            p_val, i_val, k_val = tinfo.proportion, tinfo.intensity, tinfo.variance_reduction
        else
            p_req = truncation_fraction === nothing ? 0.2 : truncation_fraction
            tinfo = truncation_selection_intensity(p_req)
            p_val, i_val, k_val = tinfo.proportion, tinfo.intensity, tinfo.variance_reduction
        end
        if variance_reduction_k !== nothing
            k_val = _check_nonnegative(variance_reduction_k, :variance_reduction_k)
            k_val < 1.0 || throw(AdaptationDomainError(:variance_reduction_k, k_val, "must lie in [0, 1)"))
        end
    end

    rG_mat = r_G_wild === nothing ? nothing : _normalize_r_G_matrix(r_G_wild, m)
    h2_rat = wild_h2_ratio isa Real ? fill(_check_nonnegative(wild_h2_ratio, :wild_h2_ratio), m) :
        begin
            length(wild_h2_ratio) == m ||
            throw(DimensionMismatch("wild_h2_ratio length must match trait dimension ($m)"))
            Float64[_check_nonnegative(x, :wild_h2_ratio) for x in wild_h2_ratio]
        end
    sd_rat = wild_sd_ratio isa Real ? fill(_check_positive(wild_sd_ratio, :wild_sd_ratio), m) :
        begin
            length(wild_sd_ratio) == m ||
            throw(DimensionMismatch("wild_sd_ratio length must match trait dimension ($m)"))
            Float64[_check_positive(x, :wild_sd_ratio) for x in wild_sd_ratio]
        end

    t_idx = if target_traits !== nothing
        ti = Int[Int(t) for t in target_traits]
        (!isempty(ti) && all(t -> 1 <= t <= m, ti) && allunique(ti)) || throw(
            AdaptationDomainError(
                :target_traits, target_traits,
                "target_traits must be non-empty unique indices in 1:$m",
            ),
        )
        ti
    elseif economic_weights !== nothing
        pos = [j for j in 1:m if economic_weights[j] != 0.0]
        isempty(pos) ? [1] : pos
    else
        [1]
    end
    t_set = Set(t_idx)
    nt_idx = Int[j for j in 1:m if !(j in t_set)]

    return SelectionProgramme(
        G_mat, P_mat, t_names, sel_mode, b_vec, S_vec, p_val, i_val, k_val, ng, nef, pl,
        bulmer, rG_mat, h2_rat, sd_rat, fst, decay, gp_acc, t_idx, nt_idx,
    )
end

function SelectionProgramme(
        spec::GeneticCovarianceSpec;
        P::Union{Nothing, AbstractMatrix{<:Real}} = spec.P,
        kwargs...,
    )
    P_use = P === nothing ? (2.0 .* spec.G) : P
    return SelectionProgramme(
        spec.G, P_use;
        trait_names = spec.trait_names,
        index_weights = spec.selection_gradient,
        kwargs...,
    )
end

"""
    SelectionTrajectory

Multi-generation output from [`simulate_selection_response`](@ref) tracking breeding-value
response, Bulmer gametic-phase disequilibrium, genetic-drift variance erosion, genomic
prediction transfer accuracy, Falconer (1952) wild correlated response, and pleiotropic load
on non-target fitness traits.

Implements `Tables.jl` row and column access over generations `0:n_generations`.
"""
struct SelectionTrajectory
    programme::SelectionProgramme
    generations::Vector{Int}
    mean_phenotype::Matrix{Float64}          # (T + 1) × m
    response::Matrix{Float64}                # T × m
    wild_response::Matrix{Float64}           # T × m
    cumulative_wild_response::Matrix{Float64} # (T + 1) × m
    G_series::Vector{Matrix{Float64}}        # length T + 1
    P_series::Vector{Matrix{Float64}}        # length T + 1
    D_series::Vector{Matrix{Float64}}        # length T + 1 (Bulmer disequilibrium)
    heritability::Matrix{Float64}            # (T + 1) × m
    index_heritability::Vector{Float64}      # length T + 1
    variance_retention::Vector{Float64}      # length T + 1, tr(G_t) / tr(G_0)
    effective_accuracy::Vector{Float64}      # length T
    pleiotropic_load::Vector{Float64}        # length T + 1 (sum of negative changes on non-target traits)
end

"""
    simulate_selection_response(prog::SelectionProgramme) -> SelectionTrajectory

Simulate `prog.n_generations` generations of multivariate directional selection via the
multivariate breeder's equation ``\\Delta \\bar{\\mathbf{z}}_t = \\mathbf{G}_t \\mathbf{P}_t^{-1} \\mathbf{S}_t``
(using `EffectivePopulationSize.lande_response`), coupled with:

1. **Exact multivariate Bulmer (1971) / Tallis (1987) gametic-phase disequilibrium**:
   ```math
   \\mathbf{D}_{t+1} = \\rho_{\\text{drift}} \\left(
     \\frac{1}{2} \\mathbf{D}_t -
     \\frac{1}{2} k \\frac{(\\mathbf{G}_t \\mathbf{b})(\\mathbf{G}_t \\mathbf{b})^\\top}{\\mathbf{b}^\\top \\mathbf{P}_t \\mathbf{b}}
   \\right), \\qquad
   \\mathbf{G}_{t+1} = \\mathbf{G}_{\\text{genic}, t+1} + \\mathbf{D}_{t+1},
   ```
   where ``\\rho_{\\text{drift}} = 1 - 1 / (\\text{ploidy} \\cdot N_e)`` erodes genic
   variance ``\\mathbf{G}_{\\text{genic}, t+1} = \\rho_{\\text{drift}} \\mathbf{G}_{\\text{genic}, t}``
   (when ``N_e = \\infty``, ``\\mathbf{G}_{\\text{genic}, t} \\equiv \\mathbf{G}_0``).
2. **Genomic-prediction cross-population transfer**: when `prog.genomic_accuracy` or
   `prog.fst_transfer > 0` is configured, applies
   `EffectivePopulationSize.gp_transfer_accuracy`.
3. **Falconer (1952) captive-to-wild ``G \\times E`` correlated response**: maps each
   generation's captive response ``\\Delta \\bar{\\mathbf{z}}_t`` to the wild environment via
   ``\\mathbf{S}_{\\text{scale}} \\mathbf{R}_{G,\\text{wild}} \\Delta \\bar{\\mathbf{z}}_t``.
"""
function simulate_selection_response(prog::SelectionProgramme)::SelectionTrajectory
    T = prog.n_generations
    m = size(prog.G, 1)
    E_mat = _symmetrize(prog.P .- prog.G)
    rho_drift = isinf(prog.ne) ? 1.0 : (1.0 - 1.0 / (prog.ploidy * prog.ne))

    gens = collect(0:T)
    mean_z = zeros(Float64, T + 1, m)
    resp = zeros(Float64, T, m)
    w_resp = zeros(Float64, T, m)
    cum_w = zeros(Float64, T + 1, m)
    G_ser = Vector{Matrix{Float64}}(undef, T + 1)
    P_ser = Vector{Matrix{Float64}}(undef, T + 1)
    D_ser = Vector{Matrix{Float64}}(undef, T + 1)
    h2_mat = zeros(Float64, T + 1, m)
    idx_h2 = zeros(Float64, T + 1)
    var_ret = zeros(Float64, T + 1)
    eff_acc = zeros(Float64, T)
    pleio_load = zeros(Float64, T + 1)

    G_genic = copy(prog.G)
    D_t = zeros(Float64, m, m)
    G_t = copy(prog.G)
    P_t = copy(prog.P)
    tr_G0 = tr(prog.G)
    b = prog.index_weights

    # Precompute Falconer (1952) scaling factors sqrt(h2_wild / h2_lab) * sd_ratio
    gxe_scale = sqrt.(prog.wild_h2_ratio) .* prog.wild_sd_ratio
    R_gxe = prog.r_G_wild === nothing ? Matrix{Float64}(I, m, m) : prog.r_G_wild

    function _record_state!(step_idx::Int, G_cur::Matrix{Float64}, P_cur::Matrix{Float64}, D_cur::Matrix{Float64})
        G_ser[step_idx] = copy(G_cur)
        P_ser[step_idx] = copy(P_cur)
        D_ser[step_idx] = copy(D_cur)
        for j in 1:m
            h2_mat[step_idx, j] = P_cur[j, j] > 0.0 ? clamp(G_cur[j, j] / P_cur[j, j], 0.0, 1.0) : 0.0
        end
        v_I = dot(b, P_cur * b)
        v_A_I = max(0.0, dot(b, G_cur * b))
        idx_h2[step_idx] = v_I > 0.0 ? clamp(v_A_I / v_I, 0.0, 1.0) : 0.0
        var_ret[step_idx] = tr_G0 > 0.0 ? tr(G_cur) / tr_G0 : 1.0
        return nothing
    end

    _record_state!(1, G_t, P_t, D_t)

    for t in 1:T
        # Compute selection gradient beta_t and response dz_t
        if prog.selection_mode === :differential
            S_t = prog.selection_differential::Vector{Float64}
            beta_t = cholesky(Symmetric(P_t)) \ S_t
            dz_pheno = lande_response(G_t, beta_t)
            b_dir = beta_t
            denom_sel = dot(b_dir, P_t * b_dir)
            h_I = denom_sel > 0.0 ? sqrt(max(0.0, dot(b_dir, G_t * b_dir)) / denom_sel) : 0.0
        else
            b_dir = b
            denom_sel = dot(b_dir, P_t * b_dir)
            sd_I = sqrt(max(0.0, denom_sel))
            beta_t = sd_I > 0.0 ? (prog.selection_intensity / sd_I) .* b_dir : zeros(Float64, m)
            dz_pheno = lande_response(G_t, beta_t)
            h_I = denom_sel > 0.0 ? sqrt(max(0.0, dot(b_dir, G_t * b_dir)) / denom_sel) : 0.0
        end

        if prog.genomic_accuracy !== nothing
            r_tr = gp_transfer_accuracy(
                prog.genomic_accuracy, prog.fst_transfer; decay_rate = prog.gp_decay_rate,
            )
            eff_acc[t] = r_tr
            v_A_dir = max(0.0, dot(b_dir, G_t * b_dir))
            dz_t = v_A_dir > 0.0 ?
                (prog.selection_intensity * r_tr / sqrt(v_A_dir)) .* (G_t * b_dir) :
                zeros(Float64, m)
        elseif prog.fst_transfer > 0.0
            attenuation = gp_transfer_accuracy(1.0, prog.fst_transfer; decay_rate = prog.gp_decay_rate)
            eff_acc[t] = h_I * attenuation
            dz_t = attenuation .* dz_pheno
        else
            eff_acc[t] = h_I
            dz_t = dz_pheno
        end

        dw_t = gxe_scale .* (R_gxe * dz_t)

        for j in 1:m
            resp[t, j] = dz_t[j]
            mean_z[t + 1, j] = mean_z[t, j] + dz_t[j]
            w_resp[t, j] = dw_t[j]
            cum_w[t + 1, j] = cum_w[t, j] + dw_t[j]
        end

        # Track cumulative deleterious correlated load on non-target fitness traits
        load_t = 0.0
        for j in prog.non_target_traits
            if mean_z[t + 1, j] < 0.0
                load_t += -mean_z[t + 1, j]
            end
        end
        pleio_load[t + 1] = load_t

        # Update G_genic (drift) and D_t (exact multivariate Bulmer disequilibrium)
        G_genic_next = rho_drift .* G_genic
        if prog.bulmer && prog.variance_reduction_k > 0.0
            Gb = G_t * b_dir
            sel_cov = if prog.genomic_accuracy !== nothing
                v_A_dir = dot(b_dir, Gb)
                v_A_dir > 0.0 ?
                    ((prog.variance_reduction_k * eff_acc[t]^2) / v_A_dir) .* (Gb * transpose(Gb)) :
                    zeros(Float64, m, m)
            else
                denom_sel > 0.0 ?
                    (prog.variance_reduction_k / denom_sel) .* (Gb * transpose(Gb)) :
                    zeros(Float64, m, m)
            end
            D_next = _symmetrize(rho_drift .* (0.5 .* D_t .- 0.5 .* sel_cov))
        else
            D_next = zeros(Float64, m, m)
        end

        G_next = _symmetrize(G_genic_next .+ D_next)
        # Guard against tiny numerical negative eigenvalues near singular boundary
        F_eig = eigen(Symmetric(G_next))
        if minimum(F_eig.values) < 0.0
            vals_clamped = max.(0.0, F_eig.values)
            G_next = _symmetrize(F_eig.vectors * Diagonal(vals_clamped) * transpose(F_eig.vectors))
            D_next = _symmetrize(G_next .- G_genic_next)
        end
        P_next = _symmetrize(G_next .+ E_mat)

        G_genic = G_genic_next
        D_t = D_next
        G_t = G_next
        P_t = P_next
        _record_state!(t + 1, G_t, P_t, D_t)
    end

    return SelectionTrajectory(
        prog, gens, mean_z, resp, w_resp, cum_w, G_ser, P_ser, D_ser,
        h2_mat, idx_h2, var_ret, eff_acc, pleio_load,
    )
end
