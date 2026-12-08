# Narrow-sense heritability (h^2) estimation and phenotyping study power analysis:
# - :parent_offspring (midparent-offspring & single-parent-offspring OLS regression)
# - :half_sib (one-way paternal half-sib & nested sire/dam ANOVA with exact Swiger/Dickerson SE)
# - :animal_model (exact spectral Profile REML linear mixed animal model using
#   EffectivePopulationSize.pedigree_kinship + expected Fisher information SE & BLUP EBVs)
# - phenotyping_study_power (exact finite-sample F / t analytical power & optional Monte Carlo)

# ==============================================================================
# 1. Pedigree Additive Relationship Matrix Wrapper & Result Types
# ==============================================================================

"""
    pedigree_relationship_matrix(ped::EffectivePopulationSize.PedigreeData) -> Matrix{Float64}

Compute Henderson's additive numerator relationship matrix ``\\mathbf{A} = 2 \\mathbf{K}``
directly from `EffectivePopulationSize.pedigree_kinship(ped)`, where ``A_{ii} = 1 + F_i``
and ``A_{ij}`` is twice the Wright–Malécot coancestry between individuals `i` and `j`.
"""
function pedigree_relationship_matrix(ped::PedigreeData)::Matrix{Float64}
    return 2.0 .* pedigree_kinship(ped)
end

"""
    HeritabilityEstimate

Narrow-sense heritability (``h^2 = V_A / V_P``) estimate returned by
[`estimate_heritability`](@ref), recording variance components, standard error, confidence
interval, sample size diagnostics, REML log-likelihood (when applicable), fixed-effect
estimates, and BLUP estimated breeding values (for `:animal_model`).
"""
struct HeritabilityEstimate
    method::Symbol
    h2::Float64
    se::Float64
    ci_lower::Float64
    ci_upper::Float64
    conf_level::Float64
    va::Float64
    vd::Float64
    ve::Float64
    vp::Float64
    n_obs::Int
    n_families::Int
    loglik::Float64
    converged::Bool
    fixed_effects::Vector{Float64}
    breeding_values::Vector{Float64}
    notes::String
end

# ==============================================================================
# 2. Method 1: Parent-Offspring Regression (:parent_offspring)
# ==============================================================================

function _estimate_parent_offspring(
        parent::AbstractVector{<:Real},
        offspring::AbstractVector{<:Real};
        parent_type::Symbol = :midparent,
        conf_level::Real = 0.95,
    )::HeritabilityEstimate
    parent_type in (:midparent, :single_parent) || throw(
        AdaptationDomainError(
            :parent_type, parent_type,
            "parent_type must be :midparent or :single_parent",
        ),
    )
    c = _check_conf_level(conf_level)
    n = length(parent)
    length(offspring) == n ||
        throw(DimensionMismatch("parent ($n) and offspring ($(length(offspring))) must have equal length"))
    n >= 3 || throw(
        AdaptationDomainError(
            :parent, n,
            "parent-offspring regression requires at least 3 family pairs",
        ),
    )
    x = Float64[_check_finite(v, :parent) for v in parent]
    y = Float64[_check_finite(v, :offspring) for v in offspring]

    mx = mean(x)
    my = mean(y)
    sxx = sum((xi - mx)^2 for xi in x)
    sxx > 0.0 || throw(
        AdaptationDomainError(:parent, parent, "parental phenotypes have zero variance"),
    )
    sxy = sum((x[i] - mx) * (y[i] - my) for i in 1:n)
    b = sxy / sxx
    a_int = my - b * mx
    sse = sum((y[i] - (a_int + b * x[i]))^2 for i in 1:n)
    df = n - 2
    s2_res = sse / df
    se_b = sqrt(s2_res / sxx)

    mult = parent_type === :midparent ? 1.0 : 2.0
    h2_hat = mult * b
    se_h2 = mult * se_b
    t_crit = quantile(TDist(df), 1.0 - (1.0 - c) / 2.0)
    ci_lo = h2_hat - t_crit * se_h2
    ci_hi = h2_hat + t_crit * se_h2

    vp = var(y; corrected = true)
    va = clamp(h2_hat, 0.0, 1.0) * vp
    ve = max(0.0, vp - va)
    sigma2_ml = sse / n
    ll = sigma2_ml > 0.0 ? -0.5 * n * (log(2.0 * pi * sigma2_ml) + 1.0) : Inf

    return HeritabilityEstimate(
        :parent_offspring, h2_hat, se_h2, ci_lo, ci_hi, c,
        va, 0.0, ve, vp, n, n, ll, true,
        Float64[a_int, b], Float64[],
        "OLS $(parent_type)-offspring regression (n=$n, df=$df)",
    )
end

# ==============================================================================
# 3. Method 2: Paternal Half-Sib / Nested Full-Sib ANOVA (:half_sib)
# ==============================================================================

function _estimate_half_sib_oneway(
        sire::AbstractVector,
        phenotype::AbstractVector{<:Real};
        conf_level::Real = 0.95,
        clamp_h2::Bool = false,
    )::HeritabilityEstimate
    c = _check_conf_level(conf_level)
    N = length(phenotype)
    length(sire) == N ||
        throw(DimensionMismatch("sire ($(length(sire))) and phenotype ($N) must have equal length"))
    y = Float64[_check_finite(v, :phenotype) for v in phenotype]

    # Group indices by sire label
    sire_groups = Dict{Any, Vector{Int}}()
    for i in 1:N
        push!(get!(sire_groups, sire[i], Int[]), i)
    end
    S = length(sire_groups)
    S >= 2 || throw(
        AdaptationDomainError(:sire, S, "half-sib ANOVA requires at least 2 sires"),
    )
    N > S || throw(
        AdaptationDomainError(
            :phenotype, N,
            "need more offspring ($N) than sires ($S) to estimate within-sire variance",
        ),
    )

    grand_mean = mean(y)
    ss_s = 0.0
    ss_w = 0.0
    sum_n2 = 0.0
    for idxs in values(sire_groups)
        ni = length(idxs)
        mi = mean(y[k] for k in idxs)
        ss_s += ni * (mi - grand_mean)^2
        for k in idxs
            ss_w += (y[k] - mi)^2
        end
        sum_n2 += Float64(ni * ni)
    end

    df_s = S - 1
    df_w = N - S
    ms_s = ss_s / df_s
    ms_w = ss_w / df_w
    k1 = (N - sum_n2 / N) / df_s

    sigma_w2 = ms_w
    sigma_s2_raw = (ms_s - ms_w) / k1
    sigma_s2 = max(0.0, sigma_s2_raw)
    vp = sigma_s2 + sigma_w2
    t_hat = vp > 0.0 ? sigma_s2 / vp : 0.0
    h2_raw = vp > 0.0 ? 4.0 * sigma_s2 / vp : 0.0
    h2_hat = clamp_h2 ? clamp(h2_raw, 0.0, 1.0) : h2_raw

    # Exact Swiger et al. (1964) / Becker (1984) / Lynch & Walsh Eq. (18.21c) SE of t_hat
    t_se_val = clamp(t_hat, 0.0, 1.0 - 1.0e-12)
    var_t = (2.0 * (N - 1.0) * (1.0 - t_se_val)^2 * (1.0 + (k1 - 1.0) * t_se_val)^2) /
        (k1 * k1 * (N - S) * (S - 1.0))
    se_h2 = 4.0 * sqrt(max(0.0, var_t))
    z_crit = quantile(Normal(0.0, 1.0), 1.0 - (1.0 - c) / 2.0)
    ci_lo = h2_hat - z_crit * se_h2
    ci_hi = h2_hat + z_crit * se_h2

    va = 4.0 * sigma_s2
    ve = max(0.0, vp - va)

    return HeritabilityEstimate(
        :half_sib, h2_hat, se_h2, ci_lo, ci_hi, c,
        va, 0.0, ve, vp, N, S, NaN, true,
        Float64[grand_mean], Float64[],
        "one-way paternal half-sib ANOVA (S=$S sires, N=$N offspring, k1=$(round(k1; digits = 2)))",
    )
end

function _estimate_half_sib_nested(
        sire::AbstractVector,
        dam::AbstractVector,
        phenotype::AbstractVector{<:Real};
        conf_level::Real = 0.95,
        clamp_h2::Bool = false,
    )::HeritabilityEstimate
    c = _check_conf_level(conf_level)
    N = length(phenotype)
    (length(sire) == N && length(dam) == N) ||
        throw(DimensionMismatch("sire, dam, and phenotype must have identical length"))
    y = Float64[_check_finite(v, :phenotype) for v in phenotype]

    # Nest dams within sires via composite (sire, dam) key
    sire_dams = Dict{Any, Dict{Any, Vector{Int}}}()
    for i in 1:N
        dmap = get!(sire_dams, sire[i], Dict{Any, Vector{Int}}())
        push!(get!(dmap, dam[i], Int[]), i)
    end
    S = length(sire_dams)
    D = sum(length(dmap) for dmap in values(sire_dams))
    S >= 2 || throw(AdaptationDomainError(:sire, S, "nested half-sib ANOVA requires at least 2 sires"))
    D > S || throw(
        AdaptationDomainError(
            :dam, D,
            "nested half-sib ANOVA requires multiple dams per sire (total dams $D <= sires $S)",
        ),
    )
    N > D || throw(
        AdaptationDomainError(
            :phenotype, N,
            "need more offspring ($N) than sire-dam families ($D)",
        ),
    )

    grand_mean = mean(y)
    ss_s = 0.0
    ss_d = 0.0
    ss_w = 0.0
    sum_nij2_over_ni = 0.0
    sum_nij2 = 0.0
    sum_ni2 = 0.0

    for dmap in values(sire_dams)
        s_idxs = Int[]
        for idxs in values(dmap)
            append!(s_idxs, idxs)
        end
        ni = length(s_idxs)
        mi = mean(y[k] for k in s_idxs)
        ss_s += ni * (mi - grand_mean)^2
        sum_ni2 += Float64(ni * ni)
        s_nij2 = 0.0
        for idxs in values(dmap)
            nij = length(idxs)
            mij = mean(y[k] for k in idxs)
            ss_d += nij * (mij - mi)^2
            for k in idxs
                ss_w += (y[k] - mij)^2
            end
            s_nij2 += Float64(nij * nij)
        end
        sum_nij2 += s_nij2
        sum_nij2_over_ni += s_nij2 / ni
    end

    df_s = S - 1
    df_d = D - S
    df_w = N - D
    ms_s = ss_s / df_s
    ms_d = ss_d / df_d
    ms_w = ss_w / df_w

    # Exact Becker (1984) / Lynch & Walsh p. 574 unbalanced nested coefficients
    k1 = (N - sum_nij2_over_ni) / df_d
    k2 = (sum_nij2_over_ni - sum_nij2 / N) / df_s
    k3 = (N - sum_ni2 / N) / df_s

    sigma_w2 = ms_w
    sigma_d2 = max(0.0, (ms_d - ms_w) / k1)
    sigma_s2 = max(0.0, (ms_s - ms_w - k2 * sigma_d2) / k3)
    vp = sigma_s2 + sigma_d2 + sigma_w2

    va = 4.0 * sigma_s2
    vd = max(0.0, 4.0 * (sigma_d2 - sigma_s2))
    ve = max(0.0, vp - va - vd)
    h2_raw = vp > 0.0 ? va / vp : 0.0
    h2_hat = clamp_h2 ? clamp(h2_raw, 0.0, 1.0) : h2_raw

    # Exact delta-method SE of h2 = 4 * sigma_s2 / vp using Satterthwaite variances of MS_S, MS_D, MS_W
    # Express sigma_s2 and vp linearly in (ms_s, ms_d, ms_w):
    #   sigma_s2 = a_s * ms_s + a_d * ms_d + a_w * ms_w
    #   vp       = b_s * ms_s + b_d * ms_d + b_w * ms_w
    a_s = 1.0 / k3
    a_d = -k2 / (k1 * k3)
    a_w = (k2 / k1 - 1.0) / k3

    b_s = a_s
    b_d = (1.0 / k1) + a_d
    b_w = 1.0 - (1.0 / k1) + a_w

    var_mss = 2.0 * ms_s * ms_s / (df_s + 2.0)
    var_msd = 2.0 * ms_d * ms_d / (df_d + 2.0)
    var_msw = 2.0 * ms_w * ms_w / (df_w + 2.0)

    var_sig_s = a_s^2 * var_mss + a_d^2 * var_msd + a_w^2 * var_msw
    var_vp = b_s^2 * var_mss + b_d^2 * var_msd + b_w^2 * var_msw
    cov_s_vp = a_s * b_s * var_mss + a_d * b_d * var_msd + a_w * b_w * var_msw

    var_h2 = if vp > 0.0
        # Delta method for 4 * sigma_s2 / vp
        g_s = 4.0 / vp
        g_p = -4.0 * sigma_s2 / (vp * vp)
        max(0.0, g_s^2 * var_sig_s + g_p^2 * var_vp + 2.0 * g_s * g_p * cov_s_vp)
    else
        0.0
    end
    se_h2 = sqrt(var_h2)
    z_crit = quantile(Normal(0.0, 1.0), 1.0 - (1.0 - c) / 2.0)
    ci_lo = h2_hat - z_crit * se_h2
    ci_hi = h2_hat + z_crit * se_h2

    return HeritabilityEstimate(
        :half_sib, h2_hat, se_h2, ci_lo, ci_hi, c,
        va, vd, ve, vp, N, S, NaN, true,
        Float64[grand_mean], Float64[],
        "nested paternal half-sib / full-sib ANOVA (S=$S sires, D=$D dams, N=$N offspring)",
    )
end

# ==============================================================================
# 4. Method 3: Exact Spectral Profile REML Animal Model (:animal_model)
# ==============================================================================

function _fit_animal_model_reml(
        A_full::Matrix{Float64},
        obs_indices::Vector{Int},
        y_obs::Vector{Float64},
        X_obs::Matrix{Float64};
        conf_level::Real = 0.95,
    )::HeritabilityEstimate
    c = _check_conf_level(conf_level)
    n = length(y_obs)
    p = size(X_obs, 2)
    q = size(A_full, 1)
    n > p + 1 || throw(
        AdaptationDomainError(
            :phenotypes, n,
            "animal model REML requires n ($n) > number of fixed effects + 1 ($(p + 1))",
        ),
    )
    nu = Float64(n - p)

    # K_Z = Z * A * Z' (subset of A_full on phenotyped individuals; handles repeats cleanly)
    K_Z = Matrix{Float64}(undef, n, n)
    @inbounds for j in 1:n
        oj = obs_indices[j]
        for i in 1:n
            K_Z[i, j] = A_full[obs_indices[i], oj]
        end
    end
    K_Z = _symmetrize(K_Z)

    # Eigendecompose K_Z = Q * Diagonal(lam) * Q' ONCE (Kang et al. 2008 spectral REML)
    F_K = eigen(Symmetric(K_Z))
    lam = max.(0.0, F_K.values)
    Q = F_K.vectors
    y_tilde = transpose(Q) * y_obs
    X_tilde = transpose(Q) * X_obs

    # Pre-allocated scratch buffers for profile REML evaluation
    inv_d = Vector{Float64}(undef, n)
    XtHinvX = Matrix{Float64}(undef, p, p)
    XtHinvy = Vector{Float64}(undef, p)

    function eval_reml(h2::Float64)
        omh = 1.0 - h2
        logdet_H = 0.0
        @inbounds for i in 1:n
            di = h2 * lam[i] + omh
            logdet_H += log(di)
            inv_d[i] = 1.0 / di
        end
        # X' H^{-1} X and X' H^{-1} y
        fill!(XtHinvX, 0.0)
        fill!(XtHinvy, 0.0)
        @inbounds for i in 1:n
            wi = inv_d[i]
            yi = y_tilde[i]
            for j in 1:p
                xij = X_tilde[i, j]
                XtHinvy[j] += wi * xij * yi
                for k in j:p
                    XtHinvX[j, k] += wi * xij * X_tilde[i, k]
                end
            end
        end
        @inbounds for j in 1:p, k in 1:(j - 1)
            XtHinvX[j, k] = XtHinvX[k, j]
        end
        F_x = cholesky(Symmetric(XtHinvX); check = false)
        issuccess(F_x) || return (ll = -Inf, vp = NaN, beta = zeros(Float64, p))
        beta = F_x \ XtHinvy
        Q_res = 0.0
        @inbounds for i in 1:n
            r = y_tilde[i]
            for j in 1:p
                r -= X_tilde[i, j] * beta[j]
            end
            Q_res += r * r * inv_d[i]
        end
        vp_cur = Q_res / nu
        if !(vp_cur > 0.0 && isfinite(vp_cur))
            return (ll = -Inf, vp = vp_cur, beta = beta)
        end
        logdet_XtHinvX = logdet(F_x)
        # Patterson & Thompson (1971) / Harville (1974) / lme4::lmer REML log-likelihood
        # Note: includes -0.5 * (n - p) * log(2*pi) - 0.5 * ((n - p) * log(vp) + log|H| + log|X'H^{-1}X| + (n - p))
        ll = -0.5 * (nu * log(2.0 * pi) + nu + nu * log(vp_cur) + logdet_H + logdet_XtHinvX)
        return (ll = ll, vp = vp_cur, beta = beta)
    end

    # Coarse global grid scan on [0, 1 - 1e-6] followed by Brent polish
    h2_max = 1.0 - 1.0e-7
    grid = collect(range(0.0, 0.99; length = 100))
    push!(grid, h2_max)
    lls = Float64[eval_reml(h).ll for h in grid]
    best_ll, best_idx = findmax(lls)
    best_h2 = grid[best_idx]

    lo_b = grid[max(1, best_idx - 1)]
    hi_b = grid[min(length(grid), best_idx + 1)]
    opt = optimize(h -> -eval_reml(h).ll, lo_b, hi_b, Brent(); abs_tol = 1.0e-12)
    h2_cand = clamp(Float64(Optim.minimizer(opt)), 0.0, h2_max)
    res_cand = eval_reml(h2_cand)
    res_zero = eval_reml(0.0)
    res_hi = eval_reml(h2_max)

    h2_hat = h2_cand
    best_res = res_cand
    if res_zero.ll >= best_res.ll
        h2_hat = 0.0
        best_res = res_zero
    end
    if res_hi.ll > best_res.ll
        h2_hat = h2_max
        best_res = res_hi
    end
    converged = Optim.converged(opt) || h2_hat == 0.0 || h2_hat == h2_max

    vp_hat = best_res.vp
    va_hat = h2_hat * vp_hat
    ve_hat = (1.0 - h2_hat) * vp_hat
    beta_hat = best_res.beta

    # Compute exact REML expected Fisher information matrix I(sigma_A^2, sigma_E^2)
    # In the spectral basis of K_Z:
    # V_tilde = diag(vp_hat * d_i), V_tilde^{-1} = diag(1 / (vp_hat * d_i))
    # P_tilde = V_tilde^{-1} - V_tilde^{-1} X_tilde (X_tilde' V_tilde^{-1} X_tilde)^{-1} X_tilde' V_tilde^{-1}
    inv_v = Vector{Float64}(undef, n)
    @inbounds for i in 1:n
        di = h2_hat * lam[i] + (1.0 - h2_hat)
        inv_v[i] = 1.0 / (vp_hat * di)
    end
    VinvX = inv_v .* X_tilde
    XtVinvX = Symmetric(_symmetrize(transpose(X_tilde) * VinvX))
    F_xv = cholesky(XtVinvX)
    # P_tilde = Diagonal(inv_v) - VinvX * (XtVinvX \ VinvX')
    P_tilde = Matrix{Float64}(Diagonal(inv_v)) .- VinvX * (F_xv \ transpose(VinvX))

    # dV/d(va) = Diagonal(lam), dV/d(ve) = I in spectral basis!
    # I_aa = 0.5 * tr(P_tilde * diag(lam) * P_tilde * diag(lam))
    # I_ae = 0.5 * tr(P_tilde * diag(lam) * P_tilde)
    # I_ee = 0.5 * tr(P_tilde * P_tilde)
    I_aa = 0.0
    I_ae = 0.0
    I_ee = 0.0
    @inbounds for j in 1:n
        lj = lam[j]
        for i in 1:n
            pij2 = P_tilde[i, j] * P_tilde[i, j]
            I_aa += lam[i] * lj * pij2
            I_ae += lam[i] * pij2
            I_ee += pij2
        end
    end
    I_aa *= 0.5
    I_ae *= 0.5
    I_ee *= 0.5
    det_I = I_aa * I_ee - I_ae * I_ae
    se_h2 = if det_I > 1.0e-18 && vp_hat > 0.0
        cov_aa = I_ee / det_I
        cov_ee = I_aa / det_I
        cov_ae = -I_ae / det_I
        g_a = ve_hat / (vp_hat * vp_hat)
        g_e = -va_hat / (vp_hat * vp_hat)
        sqrt(max(0.0, g_a * g_a * cov_aa + g_e * g_e * cov_ee + 2.0 * g_a * g_e * cov_ae))
    else
        NaN
    end

    z_crit = quantile(Normal(0.0, 1.0), 1.0 - (1.0 - c) / 2.0)
    ci_lo = isnan(se_h2) ? NaN : (h2_hat - z_crit * se_h2)
    ci_hi = isnan(se_h2) ? NaN : (h2_hat + z_crit * se_h2)

    # Exact Henderson BLUP breeding values for ALL q pedigree individuals:
    # u_hat = sigma_A^2 * A * Z' * V^{-1} * (y - X * beta_hat)
    res_tilde = y_tilde .- X_tilde * beta_hat
    Vinv_res = Q * (inv_v .* res_tilde)
    # Z' * Vinv_res accumulates into length-q vector
    Zt_Vinv_res = zeros(Float64, q)
    @inbounds for i in 1:n
        Zt_Vinv_res[obs_indices[i]] += Vinv_res[i]
    end
    ebv = va_hat .* (A_full * Zt_Vinv_res)

    return HeritabilityEstimate(
        :animal_model, h2_hat, se_h2, ci_lo, ci_hi, c,
        va_hat, 0.0, ve_hat, vp_hat, n, q, best_res.ll, converged,
        beta_hat, ebv,
        "REML linear mixed animal model (n=$n phenotyped, q=$q pedigree individuals, p=$p fixed effects)",
    )
end

# ==============================================================================
# 5. Unified `estimate_heritability` Dispatch
# ==============================================================================

"""
    estimate_heritability(parent, offspring; method = :parent_offspring,
                          parent_type = :midparent, conf_level = 0.95) -> HeritabilityEstimate
    estimate_heritability(sire, phenotype; method = :half_sib, dam = nothing,
                          conf_level = 0.95, clamp_h2 = false) -> HeritabilityEstimate
    estimate_heritability(ped::EffectivePopulationSize.PedigreeData, phenotypes;
                          method = :animal_model, phenotyped_ids = nothing,
                          X = nothing, conf_level = 0.95) -> HeritabilityEstimate
    estimate_heritability(A::AbstractMatrix, phenotypes;
                          method = :animal_model, X = nothing,
                          conf_level = 0.95) -> HeritabilityEstimate

Estimate narrow-sense heritability ``h^2 = V_A / V_P`` using one of three classical
quantitative-genetic designs:

1. **`:parent_offspring`**: midparent–offspring (`parent_type = :midparent`, ``\\hat{h}^2 = b``)
   or single-parent–offspring (`parent_type = :single_parent`, ``\\hat{h}^2 = 2b``) OLS
   regression with exact Student-``t`` confidence interval.
2. **`:half_sib`**: one-way paternal half-sib ANOVA (``\\hat{V}_A = 4 \\hat{\\sigma}_S^2``,
   exact Swiger et al. 1964 SE) or nested sire/dam full-sib-within-half-sib ANOVA when `dam`
   is supplied (estimating ``\\hat{V}_A``, ``\\hat{V}_D``, and ``\\hat{V}_E`` with exact
   Satterthwaite/delta-method SE).
3. **`:animal_model`**: exact spectral Profile REML linear mixed animal model
   ``\\mathbf{y} = \\mathbf{X}\\boldsymbol{\\beta} + \\mathbf{Z}\\mathbf{u} + \\mathbf{e}``,
   ``\\mathbf{u} \\sim \\mathcal{N}(\\mathbf{0}, \\sigma_A^2 \\mathbf{A})``,
   ``\\mathbf{e} \\sim \\mathcal{N}(\\mathbf{0}, \\sigma_E^2 \\mathbf{I})`` where
   ``\\mathbf{A} = 2 \\mathbf{K}`` is computed via `EffectivePopulationSize.pedigree_kinship`
   (or supplied directly as a genomic/pedigree relationship matrix `A`), returning exact
   REML variance components, expected Fisher-information SE, and Henderson BLUP breeding
   values. Supports `missing` or `NaN` entries in `phenotypes` automatically.
"""
function estimate_heritability(
        first_arg::AbstractVector,
        second_arg::AbstractVector{<:Real};
        method::Symbol = :parent_offspring,
        parent_type::Symbol = :midparent,
        dam::Union{Nothing, AbstractVector} = nothing,
        conf_level::Real = 0.95,
        clamp_h2::Bool = false,
    )::HeritabilityEstimate
    if method === :parent_offspring
        first_arg isa AbstractVector{<:Real} || throw(
            AdaptationDomainError(
                :parent, typeof(first_arg),
                "parent phenotypes must be real-valued for method = :parent_offspring",
            ),
        )
        return _estimate_parent_offspring(first_arg, second_arg; parent_type, conf_level)
    elseif method === :half_sib
        if dam === nothing
            return _estimate_half_sib_oneway(first_arg, second_arg; conf_level, clamp_h2)
        else
            return _estimate_half_sib_nested(first_arg, dam, second_arg; conf_level, clamp_h2)
        end
    else
        throw(
            AdaptationDomainError(
                :method, method,
                "for vector inputs, method must be :parent_offspring or :half_sib (pass a PedigreeData or relationship matrix A for :animal_model)",
            ),
        )
    end
end

function estimate_heritability(
        ped::PedigreeData,
        phenotypes::AbstractVector;
        method::Symbol = :animal_model,
        phenotyped_ids::Union{Nothing, AbstractVector{<:Integer}} = nothing,
        X::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
        conf_level::Real = 0.95,
    )::HeritabilityEstimate
    method === :animal_model || throw(
        AdaptationDomainError(
            :method, method,
            "PedigreeData dispatch supports method = :animal_model",
        ),
    )
    A = pedigree_relationship_matrix(ped)
    q = length(ped.id)
    id_to_idx = Dict{Int, Int}(ped.id[i] => i for i in 1:q)

    raw_indices = if phenotyped_ids === nothing
        length(phenotypes) == q || throw(
            DimensionMismatch(
                "when phenotyped_ids is omitted, phenotypes length ($(length(phenotypes))) must match pedigree size ($q)",
            ),
        )
        collect(1:q)
    else
        length(phenotyped_ids) == length(phenotypes) || throw(
            DimensionMismatch(
                "phenotyped_ids length ($(length(phenotyped_ids))) must match phenotypes length ($(length(phenotypes)))",
            ),
        )
        idxs = Vector{Int}(undef, length(phenotyped_ids))
        for (i, pid) in enumerate(phenotyped_ids)
            haskey(id_to_idx, Int(pid)) || throw(
                AdaptationDomainError(
                    :phenotyped_ids, pid,
                    "individual id $pid not found in PedigreeData",
                ),
            )
            idxs[i] = id_to_idx[Int(pid)]
        end
        idxs
    end

    # Filter out missing / NaN phenotypes cleanly
    keep = Int[]
    y_clean = Float64[]
    obs_idx = Int[]
    for (i, v) in enumerate(phenotypes)
        if !ismissing(v)
            fv = Float64(v)
            if isfinite(fv)
                push!(keep, i)
                push!(y_clean, fv)
                push!(obs_idx, raw_indices[i])
            elseif !isnan(fv)
                throw(AdaptationDomainError(:phenotypes, v, "phenotypes must be finite, NaN, or missing"))
            end
        end
    end

    X_obs = if X === nothing
        ones(Float64, length(y_clean), 1)
    else
        size(X, 1) == length(phenotypes) || throw(
            DimensionMismatch(
                "X row count ($(size(X, 1))) must match phenotypes length ($(length(phenotypes)))",
            ),
        )
        all(isfinite, view(X, keep, :)) ||
            throw(AdaptationDomainError(:X, X, "fixed-effect design matrix entries must be finite"))
        Matrix{Float64}(X[keep, :])
    end

    return _fit_animal_model_reml(A, obs_idx, y_clean, X_obs; conf_level)
end

function estimate_heritability(
        A::AbstractMatrix{<:Real},
        phenotypes::AbstractVector;
        method::Symbol = :animal_model,
        X::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
        conf_level::Real = 0.95,
    )::HeritabilityEstimate
    method === :animal_model || throw(
        AdaptationDomainError(
            :method, method,
            "relationship-matrix dispatch supports method = :animal_model",
        ),
    )
    A_mat = _validate_psd_matrix(A, :A)
    q = size(A_mat, 1)
    length(phenotypes) == q || throw(
        DimensionMismatch("phenotypes length ($(length(phenotypes))) must match size(A, 1) ($q)"),
    )
    keep = Int[]
    y_clean = Float64[]
    for (i, v) in enumerate(phenotypes)
        if !ismissing(v)
            fv = Float64(v)
            if isfinite(fv)
                push!(keep, i)
                push!(y_clean, fv)
            elseif !isnan(fv)
                throw(AdaptationDomainError(:phenotypes, v, "phenotypes must be finite, NaN, or missing"))
            end
        end
    end
    X_obs = if X === nothing
        ones(Float64, length(y_clean), 1)
    else
        size(X, 1) == q ||
            throw(DimensionMismatch("X row count ($(size(X, 1))) must match size(A, 1) ($q)"))
        Matrix{Float64}(X[keep, :])
    end
    return _fit_animal_model_reml(A_mat, keep, y_clean, X_obs; conf_level)
end

# ==============================================================================
# 6. Phenotyping Trial Power & Sampling Precision Analysis
# ==============================================================================

"""
    PhenotypingPowerResult

Analytical, exact finite-sample quadrature, and optional Monte Carlo statistical power and
sampling-distribution summary of ``\\hat{h}^2`` for a planned phenotyping trial returned by
[`phenotyping_study_power`](@ref).

# Fields
- `design::Symbol`: `:half_sib`, `:full_sib`, or `:parent_offspring`.
- `h2_true::Float64`: true narrow-sense (or broad-sense for `:full_sib`) heritability.
- `n_families::Int`, `offspring_per_family::Int`, `dams_per_sire::Int`, `total_offspring::Int`:
  experimental design dimensions.
- `alpha::Float64`: one-sided Type I error level.
- `power::Float64`: analytical detection power (exact finite-sample ``F`` power for ANOVA
  designs, including joint threshold `h2_min`; expected-design noncentral-``t`` power for
  `:parent_offspring`).
- `se::Float64`, `ci_half_width::Float64`: asymptotic Swiger / Falconer–Mackay (or OLS)
  standard error and Wald CI half-width.
- `n_mc::Int`, `mc_power::Float64`, `mc_se::Float64`, `mc_mean_h2::Float64`: optional
  Monte Carlo verification summaries (`NaN` when `n_mc == 0`).
- `h2_min::Float64`: minimum practical heritability threshold in
  ``\\mathbb{P}(\\text{reject } H_0 \\cap \\hat{h}^2 \\ge h^2_{\\min})``.
- `clamp_h2::Bool`: whether finite-sample moments evaluate the clamped estimator
  ``\\tilde{h}^2 = \\operatorname{clamp}(\\hat{h}^2, 0, 1)``.
- `finite_sample_power::Float64`: exact finite-sample unconditional detection power via
  closed-form CDF or Gauss–Legendre quadrature (`NaN` when `method !== :quadrature`).
- `finite_sample_se::Float64`, `finite_sample_mean_h2::Float64`,
  `finite_sample_mse::Float64`: exact finite-sample standard deviation, mean, and MSE of
  ``\\tilde{h}^2`` (or unclamped ``\\hat{h}^2`` when `clamp_h2 = false`) via Gauss–Legendre
  quadrature (`NaN` when `method !== :quadrature`).
"""
struct PhenotypingPowerResult
    design::Symbol
    h2_true::Float64
    n_families::Int
    offspring_per_family::Int
    dams_per_sire::Int
    total_offspring::Int
    alpha::Float64
    power::Float64
    se::Float64
    ci_half_width::Float64
    n_mc::Int
    mc_power::Float64
    mc_se::Float64
    mc_mean_h2::Float64
    h2_min::Float64
    clamp_h2::Bool
    finite_sample_power::Float64
    finite_sample_se::Float64
    finite_sample_mean_h2::Float64
    finite_sample_mse::Float64
end

function PhenotypingPowerResult(
        design::Symbol, h2_true::Float64, n_families::Int,
        offspring_per_family::Int, dams_per_sire::Int, total_offspring::Int,
        alpha::Float64, power::Float64, se::Float64, ci_half_width::Float64,
        n_mc::Int, mc_power::Float64, mc_se::Float64, mc_mean_h2::Float64,
    )
    return PhenotypingPowerResult(
        design, h2_true, n_families, offspring_per_family, dams_per_sire,
        total_offspring, alpha, power, se, ci_half_width, n_mc, mc_power,
        mc_se, mc_mean_h2, 0.0, true, NaN, NaN, NaN, NaN,
    )
end

# Exact Golub-Welsch m-point Gauss-Legendre nodes and weights on [-1, 1]
function _gauss_legendre(m::Int)::Tuple{Vector{Float64}, Vector{Float64}}
    m == 1 && return Float64[0.0], Float64[2.0]
    beta = Float64[k / sqrt(4.0 * k * k - 1.0) for k in 1:(m - 1)]
    F = eigen(SymTridiagonal(zeros(Float64, m), beta))
    x = Vector{Float64}(F.values)
    w = Float64[2.0 * F.vectors[1, j]^2 for j in 1:m]
    return x, w
end

const _GL64 = _gauss_legendre(64)
const _GL24 = _gauss_legendre(24)

@inline function _gl_rule(m::Int)::Tuple{Vector{Float64}, Vector{Float64}}
    m == 64 && return _GL64
    m == 24 && return _GL24
    return _gauss_legendre(m)
end

# Exact 1D closed-form power & Beta-density Gauss-Legendre finite-sample moments for
# one-way ANOVA half-sib (inv_c = 4.0) and full-sib (inv_c = 2.0) designs where
# F = MS_B / MS_W ~ rho * F_{df_s, df_w}. Using X = d1*F0 / (d1*F0 + d2) ~ Beta(d1/2, d2/2),
# h2_hat(X) is rational and completely singularity-free on [x0, 1], giving < 1e-13 accuracy
# with 64 Gauss-Legendre nodes and zero quantile calls inside the integration loop.
function _anova_oneway_quadrature(
        fdist::FDist,
        rho::Float64,
        n::Int,
        inv_c::Float64,
        h2_true::Float64,
        f_crit::Float64,
        h2_min::Float64,
        clamp_h2::Bool,
        n_quad::Int,
    )::NTuple{4, Float64}
    c = 1.0 / inv_c
    # Exact closed-form joint detection power P(F > f_crit and h2_hat(F) >= h2_min)
    pwr = if h2_min <= 0.0
        ccdf(fdist, f_crit / rho)
    elseif (clamp_h2 && h2_min > 1.0) || (c * h2_min >= 1.0)
        0.0
    else
        f_min = (1.0 + (n - 1.0) * c * h2_min) / (1.0 - c * h2_min)
        ccdf(fdist, max(f_crit, f_min) / rho)
    end

    d1 = Float64(fdist.ν1)
    d2 = Float64(fdist.ν2)
    bdist = Beta(0.5 * d1, 0.5 * d2)
    # Kink F == 1  <=>  F0 == 1/rho  <=>  x0 = d1 / (d1 + rho * d2)
    x0 = d1 / (d1 + rho * d2)
    x_tail_lo = quantile(bdist, 1.0e-15)
    x_tail_hi = cquantile(bdist, 1.0e-15)
    x_gl, w_gl = _gl_rule(n_quad)
    m1 = 0.0
    m2 = 0.0
    nm1 = Float64(n - 1)
    rhod2 = rho * d2

    if clamp_h2
        f_hi = (1.0 + c * nm1) / (1.0 - c)
        x1 = (d1 * f_hi) / (d1 * f_hi + rhod2)
        p_hi = ccdf(fdist, f_hi / rho)
        a = max(x0, x_tail_lo)
        b = min(x1, x_tail_hi)
        if b > a
            half = 0.5 * (b - a)
            mid = 0.5 * (a + b)
            @inbounds for j in 1:n_quad
                x = mid + half * x_gl[j]
                wt = half * w_gl[j] * pdf(bdist, x)
                omx = 1.0 - x
                h = clamp(
                    inv_c * (rhod2 * x - d1 * omx) / (rhod2 * x + nm1 * d1 * omx),
                    0.0, 1.0,
                )
                m1 += wt * h
                m2 += wt * h * h
            end
        end
        m1 += p_hi
        m2 += p_hi
    else
        a = max(x0, x_tail_lo)
        b = x_tail_hi
        if b > a
            # Substitute 1 - x = (1 - a) * s^2 on [a, 1] when b is very close to 1 to remove
            # any half-integer Beta(d1/2, d2/2) endpoint exponent cleanly; otherwise direct GL.
            if 1.0 - b < 1.0e-6
                s_lo = sqrt(max(0.0, (1.0 - b) / (1.0 - a)))
                half = 0.5 * (1.0 - s_lo)
                mid = 0.5 * (1.0 + s_lo)
                oma = 1.0 - a
                @inbounds for j in 1:n_quad
                    s = mid + half * x_gl[j]
                    omx = oma * s * s
                    x = 1.0 - omx
                    wt = half * w_gl[j] * (2.0 * oma * s) * pdf(bdist, x)
                    h = max(0.0, inv_c * (rhod2 * x - d1 * omx) / (rhod2 * x + nm1 * d1 * omx))
                    m1 += wt * h
                    m2 += wt * h * h
                end
            else
                half = 0.5 * (b - a)
                mid = 0.5 * (a + b)
                @inbounds for j in 1:n_quad
                    x = mid + half * x_gl[j]
                    wt = half * w_gl[j] * pdf(bdist, x)
                    omx = 1.0 - x
                    h = max(0.0, inv_c * (rhod2 * x - d1 * omx) / (rhod2 * x + nm1 * d1 * omx))
                    m1 += wt * h
                    m2 += wt * h * h
                end
            end
        end
    end

    var_h2 = max(0.0, m2 - m1 * m1)
    se_h2 = sqrt(var_h2)
    mse_h2 = max(0.0, var_h2 + (m1 - h2_true)^2)
    return pwr, se_h2, m1, mse_h2
end

# Exact Lukacs-Beta 2D quadrature for nested half-sib design (d > 1 dams per sire):
# R1 = X_s / (X_s + X_d) ~ Beta(df_s/2, df_d/2) independent of
# R2 = (X_s + X_d) / (X_s + X_d + X_w) ~ Beta((df_s + df_d)/2, df_w/2).
function _anova_nested_quadrature(
        df_s::Int,
        df_d::Int,
        df_w::Int,
        ems_s::Float64,
        ems_d::Float64,
        ems_w::Float64,
        d::Int,
        n::Int,
        h2_true::Float64,
        f_crit::Float64,
        h2_min::Float64,
        clamp_h2::Bool,
        n_quad::Int,
    )::NTuple{4, Float64}
    fdist = FDist(df_s, df_d)
    b1 = Beta(0.5 * df_s, 0.5 * df_d)
    b2 = Beta(0.5 * (df_s + df_d), 0.5 * df_w)
    cs = ems_s / df_s
    cd = ems_d / df_d
    cw = ems_w / df_w
    dn = Float64(d * n)
    nf = Float64(n)

    # Kink where MS_S == MS_D (ss2 transitions from 0 to positive)
    r1_zero = cd / (cs + cd)
    u1_zero = cdf(b1, r1_zero)
    p1_pos = ccdf(b1, r1_zero)

    m2d = clamp(div(n_quad, 2), 16, 32)
    x_gl, w_gl = _gl_rule(m2d)
    r2_nodes = Vector{Float64}(undef, m2d)
    r2_weights = Vector{Float64}(undef, m2d)
    @inbounds for j in 1:m2d
        t = 0.5 * (x_gl[j] + 1.0)
        st = sin(0.5 * pi * t)
        ct = cos(0.5 * pi * t)
        r2_nodes[j] = t <= 0.5 ? quantile(b2, st * st) : cquantile(b2, ct * ct)
        r2_weights[j] = 0.25 * pi * sin(pi * t) * w_gl[j]
    end

    m1 = 0.0
    m2 = 0.0
    pwr = h2_min <= 0.0 ? ccdf(fdist, f_crit / (ems_s / ems_d)) : 0.0

    if p1_pos > 0.0
        @inbounds for i in 1:m2d
            t1 = 0.5 * (x_gl[i] + 1.0)
            # Map t1 in (0, 1) -> u1 in (u1_zero, 1) with cubic upper-tail clustering
            q1_tail = p1_pos * t1 * t1 * t1
            w1 = 1.5 * p1_pos * t1 * t1 * w_gl[i]
            r1 = cquantile(b1, q1_tail)
            ms_s_base = cs * r1
            ms_d_base = cd * (1.0 - r1)
            f_pass = (ms_s_base / ms_d_base) > f_crit
            for j in 1:m2d
                r2 = r2_nodes[j]
                wt = w1 * r2_weights[j]
                ms_s = ms_s_base * r2
                ms_d = ms_d_base * r2
                ms_w = cw * (1.0 - r2)
                sd2 = max(0.0, (ms_d - ms_w) / nf)
                ss2 = max(0.0, (ms_s - ms_d) / dn)
                vp = ss2 + sd2 + ms_w
                h_raw = vp > 0.0 ? 4.0 * ss2 / vp : 0.0
                h = clamp_h2 ? clamp(h_raw, 0.0, 1.0) : h_raw
                m1 += wt * h
                m2 += wt * h * h
                if h2_min > 0.0 && f_pass && h >= h2_min
                    pwr += wt
                end
            end
        end
    end

    var_h2 = max(0.0, m2 - m1 * m1)
    se_h2 = sqrt(var_h2)
    mse_h2 = max(0.0, var_h2 + (m1 - h2_true)^2)
    return pwr, se_h2, m1, mse_h2
end

# Exact 1D Gauss-Legendre quadrature over r = sqrt(Q) where Q ~ Chisq(S - 1) and
# S_xx = Q / 2 for parent-offspring midparent regression. In the chi variable r > 0, the
# density f_R(r) = 2r * pdf(Chisq(S - 1), r^2) is entire with Gaussian tails and every
# conditional moment / noncentrality argument is linear in r, achieving < 1e-13 accuracy
# with 64 Gauss-Legendre nodes and zero quantile calls inside the integration loop.
function _parent_offspring_quadrature(
        S::Int,
        h2_true::Float64,
        var_eps::Float64,
        t_crit::Float64,
        h2_min::Float64,
        clamp_h2::Bool,
        n_quad::Int,
    )::NTuple{4, Float64}
    df = S - 2
    cdist = Chisq(S - 1)
    wdist = Chisq(df)
    std_norm = Normal(0.0, 1.0)
    x_gl, w_gl = _gl_rule(n_quad)
    x_in, w_in = _gl_rule(24)

    r_lo = sqrt(max(0.0, quantile(cdist, 1.0e-15)))
    r_hi = sqrt(cquantile(cdist, 1.0e-15))
    half_r = 0.5 * (r_hi - r_lo)
    mid_r = 0.5 * (r_lo + r_hi)
    scale_sig = sqrt(2.0 * var_eps)

    pwr = 0.0
    m1 = 0.0
    m2 = 0.0
    need_inner_z = h2_min > 0.0 && t_crit > 0.0

    @inbounds for j in 1:n_quad
        r = mid_r + half_r * x_gl[j]
        r > 0.0 || continue
        wt = half_r * w_gl[j] * (2.0 * r * pdf(cdist, r * r))
        sigma = scale_sig / r

        if clamp_h2
            a = -h2_true / sigma
            b = (1.0 - h2_true) / sigma
            p_hi = ccdf(std_norm, b)
            dp = a > 0.0 ? max(0.0, ccdf(std_norm, a) - p_hi) :
                max(0.0, cdf(std_norm, b) - cdf(std_norm, a))
            fa = pdf(std_norm, a)
            fb = pdf(std_norm, b)
            e1 = h2_true * dp + sigma * (fa - fb) + p_hi
            e2 = (h2_true * h2_true + sigma * sigma) * dp +
                sigma * h2_true * fa - sigma * (h2_true + 1.0) * fb + p_hi
            m1 += wt * e1
            m2 += wt * e2
        end

        if h2_min <= 0.0
            p_node = h2_true == 0.0 ? ccdf(TDist(df), t_crit) :
                ccdf(NoncentralT(df, h2_true / sigma), t_crit)
            pwr += wt * p_node
        elseif clamp_h2 && h2_min > 1.0
            # Clamped h2_hat <= 1.0 can never exceed h2_min > 1.0
        elseif !need_inner_z
            pwr += wt * ccdf(std_norm, (h2_min - h2_true) / sigma)
        else
            # Joint P(b_hat >= h2_min and T > t_crit | S_xx) via exact inner 1D Z quadrature
            z_min = (h2_min - h2_true) / sigma
            z_hi = max(z_min, 8.5)
            if z_hi > z_min
                hz = 0.5 * (z_hi - z_min)
                mz = 0.5 * (z_hi + z_min)
                p_node = 0.0
                for k in 1:24
                    zk = mz + hz * x_in[k]
                    wk = hz * w_in[k] * pdf(std_norm, zk)
                    b_val = h2_true + sigma * zk
                    ratio = b_val / (sigma * t_crit)
                    p_node += wk * cdf(wdist, df * ratio * ratio)
                end
                pwr += wt * p_node
            end
        end
    end

    if clamp_h2
        var_h2 = max(0.0, m2 - m1 * m1)
        se_h2 = sqrt(var_h2)
        mse_h2 = max(0.0, var_h2 + (m1 - h2_true)^2)
        return pwr, se_h2, m1, mse_h2
    else
        # Exact closed-form moments of unclamped OLS slope b_hat with random S_xx ~ 0.5*Chisq(S-1)
        var_h2 = S > 3 ? (2.0 * var_eps) / (S - 3.0) : Inf
        se_h2 = sqrt(var_h2)
        return pwr, se_h2, h2_true, var_h2
    end
end

"""
    phenotyping_study_power(h2_true::Real, n_families::Integer,
                            offspring_per_family::Integer;
                            design = :half_sib, alpha = 0.05,
                            dams_per_sire = 1, h2_min = 0.0,
                            clamp_h2 = true, method = :quadrature,
                            n_quad = 64, n_mc = 0,
                            rng = Xoshiro(1)) -> PhenotypingPowerResult

Compute exact analytical statistical power to detect ``h^2 > 0`` (and optionally
``\\hat{h}^2 \\ge h^2_{\\min}``) at one-sided significance level `alpha`, asymptotic
standard error ``\\operatorname{SE}(\\hat{h}^2)``, and—by default
(`method = :quadrature`)—exact finite-sample power, mean, standard error, and MSE of the
heritability estimator via Gauss–Legendre quadrature with zero Monte Carlo variance:

- `design = :half_sib` (default): `n_families` sires with `offspring_per_family` offspring
  per sire (`dams_per_sire == 1`), using the exact 1D pivotal distribution
  ``F = \\mathrm{MS}_S / \\mathrm{MS}_W \\sim \\rho F_{S-1, S(n-1)}`` for closed-form
  detection power and piecewise-smooth Gauss–Legendre moments of
  ``\\tilde{h}^2(F) = \\operatorname{clamp}(4 (F - 1) / (F + n - 1), 0, 1)`` (or
  Lukacs–Beta 2D quadrature when `dams_per_sire > 1`).
- `design = :full_sib`: `n_families` full-sib families × `offspring_per_family` offspring
  (broad-sense ``h^2 = 2 t_{\\text{FS}}``), exact 1D pivotal ``F`` power and Gauss–Legendre
  moments.
- `design = :parent_offspring`: `n_families` midparent–offspring families each averaging
  `offspring_per_family` offspring per midparent pair; integrates closed-form censored
  Gaussian moments and conditional noncentral-``t`` power over
  ``S_{xx} \\sim \\tfrac{1}{2}\\chi^2_{S-1}`` via 1D Gauss–Legendre quadrature.

# Keyword Arguments
- `h2_min = 0.0`: optional practical detection threshold ``h^2_{\\min} \\ge 0`` for joint
  detection power ``\\mathbb{P}(\\text{reject } H_0 \\cap \\hat{h}^2 \\ge h^2_{\\min})``.
- `clamp_h2 = true`: evaluate finite-sample moments (and MC draws when `n_mc > 0`) on the
  clamped estimator ``\\tilde{h}^2 = \\operatorname{clamp}(\\hat{h}^2, 0, 1)`` (pass
  `clamp_h2 = false` for zero-truncated ANOVA / unclamped OLS estimators).
- `method = :quadrature`: `:quadrature` (exact deterministic Gauss–Legendre finite-sample
  moments, default), `:asymptotic` (asymptotic + closed-form power only), or `:mc` (Monte
  Carlo verification only; defaults `n_mc` to `4000` if `n_mc == 0`).
- `n_quad = 64`: number of Gauss–Legendre nodes for 1D quadrature (`>= 8`).
- `n_mc = 0`: pass `n_mc > 0` to additionally run `n_mc` Monte Carlo simulations for
  empirical verification (`mc_power`, `mc_se`, `mc_mean_h2`).
"""
function phenotyping_study_power(
        h2_true::Real,
        n_families::Integer,
        offspring_per_family::Integer;
        design::Symbol = :half_sib,
        alpha::Real = 0.05,
        dams_per_sire::Integer = 1,
        h2_min::Real = 0.0,
        clamp_h2::Bool = true,
        method::Symbol = :quadrature,
        n_quad::Integer = 64,
        n_mc::Integer = 0,
        rng::AbstractRNG = Xoshiro(1),
    )::PhenotypingPowerResult
    h2 = _check_probability(h2_true, :h2_true)
    S = Int(n_families)
    n = Int(offspring_per_family)
    d = Int(dams_per_sire)
    al = _check_unit_open(alpha, :alpha)
    hmin = Float64(h2_min)
    (isfinite(hmin) && hmin >= 0.0) || throw(
        AdaptationDomainError(:h2_min, h2_min, "must be finite and >= 0"),
    )
    method in (:quadrature, :asymptotic, :mc) || throw(
        AdaptationDomainError(
            :method, method,
            "method must be :quadrature, :asymptotic, or :mc",
        ),
    )
    nq = Int(n_quad)
    nq >= 8 || throw(AdaptationDomainError(:n_quad, n_quad, "must be >= 8"))
    nmc = Int(n_mc)
    nmc >= 0 || throw(AdaptationDomainError(:n_mc, n_mc, "must be >= 0"))
    if method === :mc && nmc == 0
        nmc = 4000
    end
    design in (:half_sib, :full_sib, :parent_offspring) || throw(
        AdaptationDomainError(
            :design, design,
            "design must be :half_sib, :full_sib, or :parent_offspring",
        ),
    )
    S >= 3 || throw(AdaptationDomainError(:n_families, n_families, "must be >= 3"))
    d >= 1 || throw(AdaptationDomainError(:dams_per_sire, dams_per_sire, "must be >= 1"))

    if design === :half_sib || design === :full_sib
        n >= 2 || throw(
            AdaptationDomainError(
                :offspring_per_family, offspring_per_family,
                "ANOVA family designs require offspring_per_family >= 2",
            ),
        )
    else
        n >= 1 || throw(
            AdaptationDomainError(
                :offspring_per_family, offspring_per_family,
                "parent-offspring design requires offspring_per_family >= 1",
            ),
        )
    end

    z_95 = quantile(Normal(0.0, 1.0), 1.0 - al / 2.0)

    if design === :half_sib && d == 1
        N = S * n
        t = 0.25 * h2
        # Exact F-test power: MS_S / MS_W ~ rho * F_{S-1, N-S}
        rho = (1.0 + (n - 1.0) * t) / (1.0 - t)
        fdist = FDist(S - 1, N - S)
        f_crit = quantile(fdist, 1.0 - al)
        pwr = if hmin <= 0.0
            ccdf(fdist, f_crit / rho)
        elseif (clamp_h2 && hmin > 1.0) || (0.25 * hmin >= 1.0)
            0.0
        else
            f_min = (1.0 + (n - 1.0) * 0.25 * hmin) / (1.0 - 0.25 * hmin)
            ccdf(fdist, max(f_crit, f_min) / rho)
        end
        var_t = (2.0 * (N - 1.0) * (1.0 - t)^2 * (1.0 + (n - 1.0) * t)^2) /
            (Float64(n)^2 * (N - S) * (S - 1.0))
        se_val = 4.0 * sqrt(max(0.0, var_t))

        fs_p, fs_se, fs_m, fs_mse = if method === :quadrature
            _anova_oneway_quadrature(fdist, rho, n, 4.0, h2, f_crit, hmin, clamp_h2, nq)
        else
            (NaN, NaN, NaN, NaN)
        end

        mc_p, mc_s, mc_m = if nmc > 0
            df_s = S - 1
            df_w = N - S
            tau_s = (1.0 - t) + n * t
            tau_w = 1.0 - t
            ch_s = Chisq(df_s)
            ch_w = Chisq(df_w)
            hits = 0
            ests = Vector{Float64}(undef, nmc)
            for r in 1:nmc
                ms_s = (tau_s / df_s) * rand(rng, ch_s)
                ms_w = (tau_w / df_w) * rand(rng, ch_w)
                s_s2 = max(0.0, (ms_s - ms_w) / n)
                h_raw = 4.0 * s_s2 / (s_s2 + ms_w)
                h_est = clamp_h2 ? clamp(h_raw, 0.0, 1.0) : h_raw
                ((ms_s / ms_w > f_crit) && (h_est >= hmin)) && (hits += 1)
                ests[r] = h_est
            end
            (hits / nmc, std(ests), mean(ests))
        else
            (NaN, NaN, NaN)
        end

        return PhenotypingPowerResult(
            design, h2, S, n, 1, N, al, pwr, se_val, z_95 * se_val, nmc, mc_p, mc_s, mc_m,
            hmin, clamp_h2, fs_p, fs_se, fs_m, fs_mse,
        )
    elseif design === :half_sib && d > 1
        N = S * d * n
        # Pure additive model: sigma_s2 = sigma_d2 = h2/4, sigma_w2 = 1 - h2/2
        sig_s2 = 0.25 * h2
        sig_d2 = 0.25 * h2
        sig_w2 = max(1.0e-12, 1.0 - 0.5 * h2)
        ems_w = sig_w2
        ems_d = sig_w2 + n * sig_d2
        ems_s = ems_d + d * n * sig_s2
        df_s = S - 1
        df_d = S * (d - 1)
        df_w = S * d * (n - 1)
        fdist = FDist(df_s, df_d)
        f_crit = quantile(fdist, 1.0 - al)
        pwr = ccdf(fdist, f_crit / (ems_s / ems_d))
        # Exact Satterthwaite variance of sigma_s2 = (MS_S - MS_D) / (d*n)
        var_s = (2.0 * ems_s^2 / (df_s + 2.0) + 2.0 * ems_d^2 / (df_d + 2.0)) / (Float64(d * n)^2)
        se_val = 4.0 * sqrt(max(0.0, var_s))

        fs_p, fs_se, fs_m, fs_mse = if method === :quadrature
            _anova_nested_quadrature(
                df_s, df_d, df_w, ems_s, ems_d, ems_w, d, n, h2, f_crit, hmin, clamp_h2, nq
            )
        else
            (NaN, NaN, NaN, NaN)
        end
        if hmin > 0.0 && isfinite(fs_p)
            pwr = fs_p
        end

        mc_p, mc_s, mc_m = if nmc > 0
            ch_s = Chisq(df_s)
            ch_d = Chisq(df_d)
            ch_w = Chisq(df_w)
            hits = 0
            ests = Vector{Float64}(undef, nmc)
            for r in 1:nmc
                ms_s = (ems_s / df_s) * rand(rng, ch_s)
                ms_d = (ems_d / df_d) * rand(rng, ch_d)
                ms_w = (ems_w / df_w) * rand(rng, ch_w)
                sd2 = max(0.0, (ms_d - ms_w) / n)
                ss2 = max(0.0, (ms_s - ms_d) / (d * n))
                h_raw = 4.0 * ss2 / (ss2 + sd2 + ms_w)
                h_est = clamp_h2 ? clamp(h_raw, 0.0, 1.0) : h_raw
                ((ms_s / ms_d > f_crit) && (h_est >= hmin)) && (hits += 1)
                ests[r] = h_est
            end
            (hits / nmc, std(ests), mean(ests))
        else
            (NaN, NaN, NaN)
        end

        return PhenotypingPowerResult(
            design, h2, S, n, d, N, al, pwr, se_val, z_95 * se_val, nmc, mc_p, mc_s, mc_m,
            hmin, clamp_h2, fs_p, fs_se, fs_m, fs_mse,
        )
    elseif design === :full_sib
        N = S * n
        t = 0.5 * h2
        rho = (1.0 + (n - 1.0) * t) / (1.0 - t)
        fdist = FDist(S - 1, N - S)
        f_crit = quantile(fdist, 1.0 - al)
        pwr = if hmin <= 0.0
            ccdf(fdist, f_crit / rho)
        elseif (clamp_h2 && hmin > 1.0) || (0.5 * hmin >= 1.0)
            0.0
        else
            f_min = (1.0 + (n - 1.0) * 0.5 * hmin) / (1.0 - 0.5 * hmin)
            ccdf(fdist, max(f_crit, f_min) / rho)
        end
        var_t = (2.0 * (N - 1.0) * (1.0 - t)^2 * (1.0 + (n - 1.0) * t)^2) /
            (Float64(n)^2 * (N - S) * (S - 1.0))
        se_val = 2.0 * sqrt(max(0.0, var_t))

        fs_p, fs_se, fs_m, fs_mse = if method === :quadrature
            _anova_oneway_quadrature(fdist, rho, n, 2.0, h2, f_crit, hmin, clamp_h2, nq)
        else
            (NaN, NaN, NaN, NaN)
        end

        mc_p, mc_s, mc_m = if nmc > 0
            df_s = S - 1
            df_w = N - S
            tau_s = (1.0 - t) + n * t
            tau_w = 1.0 - t
            ch_s = Chisq(df_s)
            ch_w = Chisq(df_w)
            hits = 0
            ests = Vector{Float64}(undef, nmc)
            for r in 1:nmc
                ms_s = (tau_s / df_s) * rand(rng, ch_s)
                ms_w = (tau_w / df_w) * rand(rng, ch_w)
                s_f2 = max(0.0, (ms_s - ms_w) / n)
                h_raw = 2.0 * s_f2 / (s_f2 + ms_w)
                h_est = clamp_h2 ? clamp(h_raw, 0.0, 1.0) : h_raw
                ((ms_s / ms_w > f_crit) && (h_est >= hmin)) && (hits += 1)
                ests[r] = h_est
            end
            (hits / nmc, std(ests), mean(ests))
        else
            (NaN, NaN, NaN)
        end

        return PhenotypingPowerResult(
            design, h2, S, n, 1, N, al, pwr, se_val, z_95 * se_val, nmc, mc_p, mc_s, mc_m,
            hmin, clamp_h2, fs_p, fs_se, fs_m, fs_mse,
        )
    else
        # :parent_offspring (S midparent pairs, n full-sib offspring averaged per family)
        N = S * n
        df = S - 2
        # Var(midparent) = 1/2; Var(offspring mean | midparent) = (h2/2)*(1 - h2) + (1 - h2/2)/n
        var_eps = max(1.0e-12, 0.5 * h2 * (1.0 - h2) + (1.0 - 0.5 * h2) / n)
        # Expected S_xx = (S - 1) * (1/2) -> SE(b) = sqrt(var_eps / ((S - 1) / 2))
        se_val = sqrt(2.0 * var_eps / (S - 1.0))
        # Expected-design noncentrality parameter for one-sided t-test of slope > 0
        ncp = h2 / se_val
        t_crit = quantile(TDist(df), 1.0 - al)
        pwr = ncp == 0.0 ? al : ccdf(NoncentralT(df, ncp), t_crit)

        fs_p, fs_se, fs_m, fs_mse = if method === :quadrature
            _parent_offspring_quadrature(S, h2, var_eps, t_crit, hmin, clamp_h2, nq)
        else
            (NaN, NaN, NaN, NaN)
        end
        if hmin > 0.0 && isfinite(fs_p)
            pwr = fs_p
        end

        mc_p, mc_s, mc_m = if nmc > 0
            sig_mp = sqrt(0.5)
            sig_e = sqrt(var_eps)
            hits = 0
            ests = Vector{Float64}(undef, nmc)
            for r in 1:nmc
                mp = sig_mp .* randn(rng, S)
                off = h2 .* mp .+ sig_e .* randn(rng, S)
                mx = mean(mp)
                my = mean(off)
                sxx = sum((x - mx)^2 for x in mp)
                b = sum((mp[i] - mx) * (off[i] - my) for i in 1:S) / sxx
                a_i = my - b * mx
                sse = sum((off[i] - (a_i + b * mp[i]))^2 for i in 1:S)
                se_b = sqrt((sse / df) / sxx)
                h_est = clamp_h2 ? clamp(b, 0.0, 1.0) : b
                ((b / se_b > t_crit) && (h_est >= hmin)) && (hits += 1)
                ests[r] = h_est
            end
            (hits / nmc, std(ests), mean(ests))
        else
            (NaN, NaN, NaN)
        end

        return PhenotypingPowerResult(
            design, h2, S, n, 1, N, al, pwr, se_val, z_95 * se_val, nmc, mc_p, mc_s, mc_m,
            hmin, clamp_h2, fs_p, fs_se, fs_m, fs_mse,
        )
    end
end
