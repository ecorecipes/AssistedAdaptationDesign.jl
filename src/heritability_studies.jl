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

Analytical (and optional Monte Carlo) statistical power and standard error of ``\\hat{h}^2``
for a planned phenotyping trial returned by [`phenotyping_study_power`](@ref).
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
end

"""
    phenotyping_study_power(h2_true::Real, n_families::Integer,
                            offspring_per_family::Integer;
                            design = :half_sib, alpha = 0.05,
                            dams_per_sire = 1, n_mc = 0,
                            rng = Xoshiro(1)) -> PhenotypingPowerResult

Compute exact analytical statistical power to detect ``h^2 > 0`` at one-sided significance
level `alpha` and the asymptotic standard error ``\\operatorname{SE}(\\hat{h}^2)`` for a
quantitative-genetic phenotyping trial:

- `design = :half_sib` (default): `n_families` sires with `offspring_per_family` offspring
  per sire (or `dams_per_sire` dams per sire × `offspring_per_family` offspring per dam when
  `dams_per_sire > 1`), using the exact finite-sample ``F``-distribution power and Swiger /
  Falconer–Mackay standard error.
- `design = :full_sib`: `n_families` full-sib families × `offspring_per_family` offspring
  (broad-sense ``h^2 = 2 t_{\\text{FS}}``), exact finite-sample ``F`` power.
- `design = :parent_offspring`: `n_families` midparent–offspring families each averaging
  `offspring_per_family` offspring per midparent pair, exact regression ``t``-test power and
  slope standard error.

Pass `n_mc > 0` to additionally run `n_mc` full Monte Carlo simulations of the trial and
verify empirical power and estimator standard error.
"""
function phenotyping_study_power(
        h2_true::Real,
        n_families::Integer,
        offspring_per_family::Integer;
        design::Symbol = :half_sib,
        alpha::Real = 0.05,
        dams_per_sire::Integer = 1,
        n_mc::Integer = 0,
        rng::AbstractRNG = Xoshiro(1),
    )::PhenotypingPowerResult
    h2 = _check_probability(h2_true, :h2_true)
    S = Int(n_families)
    n = Int(offspring_per_family)
    d = Int(dams_per_sire)
    al = _check_unit_open(alpha, :alpha)
    nmc = Int(n_mc)
    design in (:half_sib, :full_sib, :parent_offspring) || throw(
        AdaptationDomainError(
            :design, design,
            "design must be :half_sib, :full_sib, or :parent_offspring",
        ),
    )
    S >= 3 || throw(AdaptationDomainError(:n_families, n_families, "must be >= 3"))
    d >= 1 || throw(AdaptationDomainError(:dams_per_sire, dams_per_sire, "must be >= 1"))
    nmc >= 0 || throw(AdaptationDomainError(:n_mc, n_mc, "must be >= 0"))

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
        pwr = ccdf(fdist, f_crit / rho)
        var_t = (2.0 * (N - 1.0) * (1.0 - t)^2 * (1.0 + (n - 1.0) * t)^2) /
            (Float64(n)^2 * (N - S) * (S - 1.0))
        se_val = 4.0 * sqrt(max(0.0, var_t))

        mc_p, mc_s, mc_m = if nmc > 0
            sig_s = sqrt(t)
            sig_w = sqrt(max(0.0, 1.0 - t))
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
                (ms_s / ms_w > f_crit) && (hits += 1)
                s_s2 = max(0.0, (ms_s - ms_w) / n)
                ests[r] = 4.0 * s_s2 / (s_s2 + ms_w)
            end
            (hits / nmc, std(ests), mean(ests))
        else
            (NaN, NaN, NaN)
        end

        return PhenotypingPowerResult(
            design, h2, S, n, 1, N, al, pwr, se_val, z_95 * se_val, nmc, mc_p, mc_s, mc_m,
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
                (ms_s / ms_d > f_crit) && (hits += 1)
                sd2 = max(0.0, (ms_d - ms_w) / n)
                ss2 = max(0.0, (ms_s - ms_d) / (d * n))
                ests[r] = 4.0 * ss2 / (ss2 + sd2 + ms_w)
            end
            (hits / nmc, std(ests), mean(ests))
        else
            (NaN, NaN, NaN)
        end

        return PhenotypingPowerResult(
            design, h2, S, n, d, N, al, pwr, se_val, z_95 * se_val, nmc, mc_p, mc_s, mc_m,
        )
    elseif design === :full_sib
        N = S * n
        t = 0.5 * h2
        rho = (1.0 + (n - 1.0) * t) / (1.0 - t)
        fdist = FDist(S - 1, N - S)
        f_crit = quantile(fdist, 1.0 - al)
        pwr = ccdf(fdist, f_crit / rho)
        var_t = (2.0 * (N - 1.0) * (1.0 - t)^2 * (1.0 + (n - 1.0) * t)^2) /
            (Float64(n)^2 * (N - S) * (S - 1.0))
        se_val = 2.0 * sqrt(max(0.0, var_t))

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
                (ms_s / ms_w > f_crit) && (hits += 1)
                s_f2 = max(0.0, (ms_s - ms_w) / n)
                ests[r] = 2.0 * s_f2 / (s_f2 + ms_w)
            end
            (hits / nmc, std(ests), mean(ests))
        else
            (NaN, NaN, NaN)
        end

        return PhenotypingPowerResult(
            design, h2, S, n, 1, N, al, pwr, se_val, z_95 * se_val, nmc, mc_p, mc_s, mc_m,
        )
    else
        # :parent_offspring (S midparent pairs, n full-sib offspring averaged per family)
        N = S * n
        df = S - 2
        # Var(midparent) = 1/2; Var(offspring mean | midparent) = (h2/2)*(1 - h2) + (1 - h2/2)/n
        var_eps = max(1.0e-12, 0.5 * h2 * (1.0 - h2) + (1.0 - 0.5 * h2) / n)
        # Expected S_xx = (S - 1) * (1/2) -> SE(b) = sqrt(var_eps / ((S - 1) / 2))
        se_val = sqrt(2.0 * var_eps / (S - 1.0))
        # Exact noncentrality parameter for one-sided t-test of slope > 0
        ncp = h2 / se_val
        t_crit = quantile(TDist(df), 1.0 - al)
        pwr = ncp == 0.0 ? al : ccdf(NoncentralT(df, ncp), t_crit)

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
                (b / se_b > t_crit) && (hits += 1)
                ests[r] = b
            end
            (hits / nmc, std(ests), mean(ests))
        else
            (NaN, NaN, NaN)
        end

        return PhenotypingPowerResult(
            design, h2, S, n, 1, N, al, pwr, se_val, z_95 * se_val, nmc, mc_p, mc_s, mc_m,
        )
    end
end
