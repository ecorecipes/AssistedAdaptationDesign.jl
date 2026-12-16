# Assisted Gene Flow (AGF) coupled migration-selection-drift dynamics under moving
# climate optima and Ryman-Laikre split-population broodstock / wild refuge optimisation.

# ==============================================================================
# 1. Coupled Migration-Selection-Drift Assisted Gene Flow Model
# ==============================================================================

"""
    AssistedGeneFlowModel(; r_max = 0.5, carrying_capacity = 500.0, omega2 = 9.0,
                          V_A0 = 0.4, V_E = 0.6, V_M = 0.002,
                          v_climate = 0.15, theta0 = 0.0, z0 = 0.0,
                          donor_mismatch = 1.5, donor_V_A = V_A0,
                          donor_tracks_climate = true, migration_rate = 0.05,
                          ne_nc_ratio = 0.2, N0 = 200.0,
                          outbreeding_penalty = 0.0, n_generations = 40,
                          extinction_threshold = 1.0)

Coupled quantitative-genetic migration–selection–drift model of Assisted Gene Flow (AGF)
into a climate-threatened local population tracking a shifting phenotypic optimum
``\\theta_t = \\theta_0 + v_{\\text{climate}} t`` (Bürger & Lynch 1995; Kirkpatrick &
Barton 1997; Aitken & Whitlock 2013).

Each generation:
1. **Assisted migration** of fraction `m = migration_rate` from a donor population at mean
   ``z_{d,t} = \\theta_t + \\Delta\\theta`` (when `donor_tracks_climate = true`) or fixed
   ``\\theta_0 + \\Delta\\theta`` shifts the local mean to
   ``\\bar{z}_t^{\\text{mig}} = (1 - m)\\bar{z}_t + m z_{d,t}`` and inflates standing
   additive genetic variance by the exact between-population divergence term
   ``m(1 - m)(z_{d,t} - \\bar{z}_t)^2``.
2. **Stabilising Gaussian selection** of width `omega2` induces standing variance load
   ``\\frac{1}{2}\\ln((\\omega^2 + V_P^{\\text{mig}})/\\omega^2)``, directional lag /
   swamping load ``(\\theta_t - \\bar{z}_t^{\\text{mig}})^2 / (2(\\omega^2 + V_P^{\\text{mig}}))``,
   and optional hybridisation outbreeding penalty ``2 m(1 - m) \\delta_{\\text{out}}``.
3. **Finite-``N_e`` genetic drift** (``N_{e,t} = \\max(1, \\rho N_t)``), stabilising-selection
   variance depletion, and mutational input `V_M` update ``V_{A,t+1}``.
"""
struct AssistedGeneFlowModel
    r_max::Float64
    carrying_capacity::Float64
    omega2::Float64
    V_A0::Float64
    V_E::Float64
    V_M::Float64
    v_climate::Float64
    theta0::Float64
    z0::Float64
    donor_mismatch::Float64
    donor_V_A::Float64
    donor_tracks_climate::Bool
    migration_rate::Float64
    ne_nc_ratio::Float64
    N0::Float64
    outbreeding_penalty::Float64
    n_generations::Int
    extinction_threshold::Float64

    function AssistedGeneFlowModel(;
            r_max::Real = 0.5,
            carrying_capacity::Real = 500.0,
            omega2::Real = 9.0,
            V_A0::Real = 0.4,
            V_E::Real = 0.6,
            V_M::Real = 0.002,
            v_climate::Real = 0.15,
            theta0::Real = 0.0,
            z0::Real = 0.0,
            donor_mismatch::Real = 1.5,
            donor_V_A::Real = V_A0,
            donor_tracks_climate::Bool = true,
            migration_rate::Real = 0.05,
            ne_nc_ratio::Real = 0.2,
            N0::Real = 200.0,
            outbreeding_penalty::Real = 0.0,
            n_generations::Integer = 40,
            extinction_threshold::Real = 1.0,
        )
        rm = _check_positive(r_max, :r_max)
        K = _check_positive_or_inf(carrying_capacity, :carrying_capacity)
        om = _check_positive(omega2, :omega2)
        va = _check_nonnegative(V_A0, :V_A0)
        ve = _check_nonnegative(V_E, :V_E)
        vm = _check_nonnegative(V_M, :V_M)
        vc = _check_finite(v_climate, :v_climate)
        th0 = _check_finite(theta0, :theta0)
        zf0 = _check_finite(z0, :z0)
        dm = _check_finite(donor_mismatch, :donor_mismatch)
        dva = _check_nonnegative(donor_V_A, :donor_V_A)
        m_rate = _check_probability(migration_rate, :migration_rate)
        rho = _check_positive(ne_nc_ratio, :ne_nc_ratio)
        rho <= 1.0 || throw(AdaptationDomainError(:ne_nc_ratio, ne_nc_ratio, "must lie in (0, 1]"))
        n_init = _check_positive(N0, :N0)
        out_pen = _check_nonnegative(outbreeding_penalty, :outbreeding_penalty)
        out_pen < 1.0 || throw(
            AdaptationDomainError(
                :outbreeding_penalty, outbreeding_penalty, "must lie in [0, 1)",
            ),
        )
        ng = Int(n_generations)
        ng >= 1 || throw(AdaptationDomainError(:n_generations, n_generations, "must be >= 1"))
        eth = _check_nonnegative(extinction_threshold, :extinction_threshold)
        return new(
            rm, K, om, va, ve, vm, vc, th0, zf0, dm, dva, donor_tracks_climate,
            m_rate, rho, n_init, out_pen, ng, eth,
        )
    end
end

"""
    AGFTrajectory

Discrete-generation trajectory returned by [`simulate_agf`](@ref) recording abundance,
phenotypic lag, additive genetic variance, swamping vs. standing-variance loads, effective
population size, and persistence outcome. Implements `Tables.jl` row and column interfaces.
"""
struct AGFTrajectory
    model::AssistedGeneFlowModel
    generations::Vector{Int}
    abundance::Vector{Float64}
    mean_phenotype::Vector{Float64}
    optimum::Vector{Float64}
    lag::Vector{Float64}
    V_A::Vector{Float64}
    N_e::Vector{Float64}
    growth_rate::Vector{Float64}
    lag_load::Vector{Float64}
    variance_load::Vector{Float64}
    outbreeding_load::Vector{Float64}
    min_abundance::Float64
    final_abundance::Float64
    persisted::Bool
end

"""
    simulate_agf(model::AssistedGeneFlowModel) -> AGFTrajectory

Simulate `model.n_generations` generations of coupled assisted gene flow, stabilising
selection under climate velocity `model.v_climate`, and finite-``N_e`` genetic drift.
"""
function simulate_agf(model::AssistedGeneFlowModel)::AGFTrajectory
    T = model.n_generations
    gens = collect(0:T)
    N = Vector{Float64}(undef, T + 1)
    z = Vector{Float64}(undef, T + 1)
    theta = Vector{Float64}(undef, T + 1)
    lag = Vector{Float64}(undef, T + 1)
    VA = Vector{Float64}(undef, T + 1)
    Ne = Vector{Float64}(undef, T + 1)
    r_vec = Vector{Float64}(undef, T)
    l_load = Vector{Float64}(undef, T)
    v_load = Vector{Float64}(undef, T)
    o_load = Vector{Float64}(undef, T)

    N[1] = model.N0
    z[1] = model.z0
    theta[1] = model.theta0
    lag[1] = model.theta0 - model.z0
    VA[1] = model.V_A0
    Ne[1] = max(1.0, model.ne_nc_ratio * model.N0)

    m = model.migration_rate
    om2 = model.omega2
    out_term = 2.0 * m * (1.0 - m) * model.outbreeding_penalty

    for t in 1:T
        th_t = model.theta0 + model.v_climate * (t - 1)
        zd_t = model.donor_tracks_climate ? (th_t + model.donor_mismatch) :
            (model.theta0 + model.donor_mismatch)

        # 1. Migration step (exact mixture mean & total variance)
        z_mig = (1.0 - m) * z[t] + m * zd_t
        diff_d = zd_t - z[t]
        va_mig = (1.0 - m) * VA[t] + m * model.donor_V_A + m * (1.0 - m) * diff_d * diff_d

        # 2. Selection & demography step
        vp_mig = va_mig + model.V_E
        vs_t = om2 + vp_mig
        lag_mig = th_t - z_mig
        vl = 0.5 * log(vs_t / om2)
        ll = (lag_mig * lag_mig) / (2.0 * vs_t)
        dd_factor = isinf(model.carrying_capacity) ? 1.0 :
            (1.0 - N[t] / model.carrying_capacity)
        r_t = model.r_max * dd_factor - vl - ll - out_term

        r_vec[t] = r_t
        v_load[t] = vl
        l_load[t] = ll
        o_load[t] = out_term

        N_next = N[t] * exp(r_t)
        if N_next < model.extinction_threshold
            N_next = 0.0
        end
        z_next = z_mig + (va_mig / vs_t) * lag_mig
        ne_t = max(1.0, model.ne_nc_ratio * max(N[t], model.extinction_threshold))
        va_after_sel = max(0.0, va_mig - (va_mig * va_mig) / (2.0 * vs_t))
        va_next = max(0.0, (1.0 - 1.0 / (2.0 * ne_t)) * va_after_sel + model.V_M)

        th_next = model.theta0 + model.v_climate * t
        N[t + 1] = N_next
        z[t + 1] = z_next
        theta[t + 1] = th_next
        lag[t + 1] = th_next - z_next
        VA[t + 1] = va_next
        Ne[t + 1] = N_next > 0.0 ? max(1.0, model.ne_nc_ratio * N_next) : 0.0
    end

    min_N = minimum(N)
    return AGFTrajectory(
        model, gens, N, z, theta, lag, VA, Ne, r_vec, l_load, v_load, o_load,
        min_N, N[end], min_N >= model.extinction_threshold,
    )
end

# Exact quasi-stationary low-density invasion growth rate r*(m) under constant climate
# velocity v_climate and donor offset donor_mismatch.
function _agf_asymptotic_growth(
        model::AssistedGeneFlowModel, m::Float64; include_variance_inflation::Bool = true,
    )
    om2 = model.omega2
    va_base = (1.0 - m) * model.V_A0 + m * model.donor_V_A
    v = model.v_climate
    dth = model.donor_mismatch
    out_term = 2.0 * m * (1.0 - m) * model.outbreeding_penalty

    # Solve fixed point for (L*, V_A^mig) by damped Picard iteration (exact in 1 step if m == 0)
    va_mig = va_base
    L_star = 0.0
    L_mig = 0.0
    for _ in 1:60
        vs = om2 + va_mig + model.V_E
        sA = va_mig / vs
        denom = 1.0 - (1.0 - m) * (1.0 - sA)
        L_new = denom > 1.0e-12 ? (v - m * (1.0 - sA) * dth) / denom : 0.0
        L_mig_new = (1.0 - m) * L_new - m * dth
        va_new = if include_variance_inflation
            va_base + m * (1.0 - m) * (L_new + dth)^2
        else
            va_base
        end
        if abs(L_new - L_star) <= 1.0e-11 && abs(va_new - va_mig) <= 1.0e-11
            L_star = L_new
            L_mig = L_mig_new
            va_mig = va_new
            break
        end
        L_star = 0.5 * L_star + 0.5 * L_new
        L_mig = L_mig_new
        va_mig = 0.5 * va_mig + 0.5 * va_new
    end
    vs = om2 + va_mig + model.V_E
    r_star = model.r_max - 0.5 * log(vs / om2) - (L_mig * L_mig) / (2.0 * vs) - out_term
    return (; r_star, lag_star = L_star, lag_mig = L_mig, va_mig)
end

"""
    AGFMigrationBounds

Safe assisted gene flow migration window `[m_min, m_max]` and optimal migration rate `m_opt`
returned by [`critical_migration_bounds`](@ref), separating climate-lag extinction
(`m < m_min`) from local-adaptation swamping (`m > m_max`).
"""
struct AGFMigrationBounds
    m_min::Float64
    m_max::Float64
    m_opt::Float64
    max_growth_rate::Float64
    no_agf_growth_rate::Float64
    zero_lag_migration::Float64
    rescue_feasible::Bool
    requires_agf::Bool
    swamping_risk::Bool
end

function _bisect_root(f, a::Float64, b::Float64)::Float64
    fa = f(a)
    lo, hi = a, b
    for _ in 1:80
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if (fa <= 0.0 && fm <= 0.0) || (fa >= 0.0 && fm >= 0.0)
            lo = mid
            fa = fm
        else
            hi = mid
        end
        abs(hi - lo) <= 1.0e-12 && break
    end
    return 0.5 * (lo + hi)
end

"""
    critical_migration_bounds(model::AssistedGeneFlowModel;
                              include_variance_inflation = true,
                              n_grid = 200) -> AGFMigrationBounds

Compute the exact quasi-stationary safe Assisted Gene Flow migration window
``[m_{\\min}, m_{\\max}] \\subseteq [0, 1]`` where the asymptotic low-density growth rate
``r^*(m) \\ge 0``, together with the optimal migration rate ``m_{\\text{opt}}`` maximising
``r^*(m)`` and the lag-cancelling rate ``m_{\\text{zero-lag}} = v / (v + \\Delta\\theta)``.

- `m < m_min`: insufficient pre-adapted gene flow to overcome climate velocity `v_climate`.
- `m > m_max`: excessive gene flow triggers local-adaptation swamping, migration variance
  load, or outbreeding load (`swamping_risk = true`).
"""
function critical_migration_bounds(
        model::AssistedGeneFlowModel;
        include_variance_inflation::Bool = true,
        n_grid::Integer = 200,
    )::AGFMigrationBounds
    ng = Int(n_grid)
    ng >= 20 || throw(AdaptationDomainError(:n_grid, n_grid, "n_grid must be >= 20"))

    r_fn(m::Float64) = _agf_asymptotic_growth(model, m; include_variance_inflation).r_star
    ms = collect(range(0.0, 1.0; length = ng + 1))
    rs = Float64[r_fn(m) for m in ms]
    r0 = rs[1]

    # Locate peak on grid and polish with Brent
    _, best_idx = findmax(rs)
    lo_b = ms[max(1, best_idx - 1)]
    hi_b = ms[min(length(ms), best_idx + 1)]
    opt_res = optimize(m -> -r_fn(m), lo_b, hi_b, Brent(); abs_tol = 1.0e-11)
    m_opt = clamp(Float64(Optim.minimizer(opt_res)), 0.0, 1.0)
    r_max_val = r_fn(m_opt)
    # Check boundary endpoints explicitly
    if r0 > r_max_val
        m_opt = 0.0
        r_max_val = r0
    end
    r1 = rs[end]
    if r1 > r_max_val
        m_opt = 1.0
        r_max_val = r1
    end

    feasible = r_max_val >= 0.0
    requires_agf = r0 < 0.0

    m_min, m_max = if !feasible
        (NaN, NaN)
    else
        # Lower bound in [0, m_opt]
        lower = if r0 >= 0.0
            0.0
        else
            # Find crossing between 0 and m_opt
            l_a = 0.0
            for j in 1:best_idx
                if rs[j] < 0.0
                    l_a = ms[j]
                else
                    break
                end
            end
            _bisect_root(r_fn, l_a, m_opt)
        end
        # Upper bound in [m_opt, 1]
        upper = if r1 >= 0.0
            1.0
        else
            u_b = 1.0
            for j in best_idx:length(ms)
                if rs[j] < 0.0
                    u_b = ms[j]
                    break
                end
            end
            _bisect_root(r_fn, m_opt, u_b)
        end
        (lower, upper)
    end

    swamping_risk = feasible && (m_max < 1.0 - 1.0e-9)
    zlag = if model.v_climate * model.donor_mismatch > 0.0
        model.v_climate / (model.v_climate + model.donor_mismatch)
    elseif model.v_climate == 0.0
        0.0
    else
        NaN
    end

    return AGFMigrationBounds(
        m_min, m_max, m_opt, r_max_val, r0, zlag, feasible, requires_agf, swamping_risk,
    )
end

# ==============================================================================
# 2. Ryman-Laikre Supportive Breeding & Split-Population Wild Refuge Optimisation
# ==============================================================================

const _BROODSTOCK_GRID_NAMES = (
    :refuge_fraction, :stocking_fraction, :effective_captive_share,
    :stocked_ne, :refuge_ne, :combined_ne, :ne_ratio,
    :adaptive_gain, :feasible,
)

const _BROODSTOCK_GRID_ROW = NamedTuple{
    _BROODSTOCK_GRID_NAMES,
    Tuple{Float64, Float64, Float64, Float64, Float64, Float64, Float64, Float64, Bool},
}

"""
    BroodstockSplitResult

Joint optimal supportive-breeding stocking fraction `x` and unstocked wild split-refuge
fraction `r_refuge` returned by [`optimal_broodstock_split`](@ref), bounding Ryman–Laikre
effective population size dilution via `EffectivePopulationSize.ryman_laikre_ne`.

Implements `Tables.jl` row and column access over `grid`.
"""
struct BroodstockSplitResult
    optimal_stocking_fraction::Float64
    optimal_refuge_fraction::Float64
    effective_captive_share::Float64
    optimal_objective::Float64
    combined_ne::Float64
    stocked_ne::Float64
    refuge_ne::Float64
    ne_ratio::Float64
    baseline_ne_wild::Float64
    ne_captive::Float64
    min_ne_ratio::Float64
    feasible::Bool
    grid::Vector{_BROODSTOCK_GRID_ROW}
end

# Exact combined effective size of an unstocked wild refuge (fraction r, N_e = r * ne_wild)
# plus a stocked compartment (fraction 1 - r) receiving captive fraction x via
# EffectivePopulationSize.ryman_laikre_ne.
function _split_population_ne(x::Float64, r::Float64, ne_wild::Float64, ne_captive::Float64)
    ne_ref = r * ne_wild
    ne_wild_managed = (1.0 - r) * ne_wild
    if ne_wild_managed <= 0.0
        return (0.0, ne_ref, ne_wild)
    end
    ne_stocked = ryman_laikre_ne(x, ne_captive, ne_wild_managed).value
    if r == 0.0
        return (ne_stocked, 0.0, ne_stocked)
    end
    # Exact two-compartment coalescence rate combining refuge (share r) and stocked zone (1 - r)
    inv_ne_comb = (r * r) / ne_ref + ((1.0 - r) * (1.0 - r)) / ne_stocked
    return (ne_stocked, ne_ref, 1.0 / inv_ne_comb)
end

function _eval_adaptive_gain(fn, x::Float64, r::Float64)::Float64
    if applicable(fn, x, r)
        return Float64(fn(x, r))
    end
    return Float64(fn((1.0 - r) * x))
end

"""
    optimal_broodstock_split(ne_wild::Real, ne_captive::Real, adaptive_gain_fn;
                             min_ne_ratio = 0.5,
                             refuge_fractions = 0.0:0.05:0.8,
                             stocking_grid = 0.0:0.01:1.0) -> BroodstockSplitResult

Jointly optimise the supportive-breeding captive stocking fraction ``x \\in [0, 1]`` within
the stocked compartment and the unstocked wild split-refuge fraction ``r \\in [0, 1)`` to
maximise expected persistence / adaptive gain `adaptive_gain_fn` subject to the Ryman–Laikre
genetic-diversity guardrail:

```math
\\frac{N_{e,\\text{combined}}(x, r)}{N_{e,\\text{wild}}} \\ge \\text{min\\_ne\\_ratio},
```

where the stocked compartment's effective size ``N_{e,\\text{stocked}}(x, r)`` is computed
via `EffectivePopulationSize.ryman_laikre_ne(x, ne_captive, (1 - r) * ne_wild)` and the
combined population effective size satisfies

```math
\\frac{1}{N_{e,\\text{combined}}(x, r)} =
\\frac{r^2}{r N_{e,w}} + \\frac{(1 - r)^2}{N_{e,\\text{stocked}}(x, r)} =
\\frac{r + (1 - r)(1 - x)^2}{N_{e,w}} + \\frac{(1 - r)^2 x^2}{N_{e,c}}.
```

`adaptive_gain_fn` may accept either two arguments `(x, r)` (stocking fraction in the
managed compartment and refuge fraction) or one argument `x_eff = (1 - r) * x` (total
captive contribution).
"""
function optimal_broodstock_split(
        ne_wild::Real,
        ne_captive::Real,
        adaptive_gain_fn;
        min_ne_ratio::Real = 0.5,
        refuge_fractions::AbstractVector{<:Real} = 0.0:0.05:0.8,
        stocking_grid::AbstractVector{<:Real} = 0.0:0.01:1.0,
    )::BroodstockSplitResult
    nw = _check_positive(ne_wild, :ne_wild)
    nc = _check_positive(ne_captive, :ne_captive)
    min_rat = _check_positive(min_ne_ratio, :min_ne_ratio)
    isempty(refuge_fractions) &&
        throw(AdaptationDomainError(:refuge_fractions, refuge_fractions, "must be non-empty"))
    isempty(stocking_grid) &&
        throw(AdaptationDomainError(:stocking_grid, stocking_grid, "must be non-empty"))

    r_vals = Float64[]
    for r in refuge_fractions
        rf = _check_nonnegative(r, :refuge_fractions)
        rf < 1.0 || throw(AdaptationDomainError(:refuge_fractions, r, "must lie in [0, 1)"))
        push!(r_vals, rf)
    end
    x_vals = Float64[_check_probability(x, :stocking_grid) for x in stocking_grid]

    rows = Vector{_BROODSTOCK_GRID_ROW}()
    sizehint!(rows, length(r_vals) * length(x_vals))

    best_obj = -Inf
    best_x = 0.0
    best_r = 0.0
    best_ne_comb = nw
    best_ne_stock = nw
    best_ne_ref = 0.0
    best_ratio = 1.0
    any_feasible = false

    for r in r_vals
        best_r_obj = -Inf
        best_r_idx = 0
        # Evaluate full grid for this refuge fraction
        r_start = length(rows) + 1
        for (xi, x) in enumerate(x_vals)
            ne_st, ne_ref, ne_comb = _split_population_ne(x, r, nw, nc)
            rat = ne_comb / nw
            feas = rat >= min_rat - 1.0e-12
            gain = _eval_adaptive_gain(adaptive_gain_fn, x, r)
            push!(
                rows,
                NamedTuple{_BROODSTOCK_GRID_NAMES}(
                    (r, x, (1.0 - r) * x, ne_st, ne_ref, ne_comb, rat, gain, feas),
                ),
            )
            if feas && gain > best_r_obj
                best_r_obj = gain
                best_r_idx = xi
            end
        end

        # Continuous Brent polish in feasible neighbourhood around best grid x for this r
        if best_r_idx > 0
            any_feasible = true
            x_best_r = x_vals[best_r_idx]
            obj_best_r = best_r_obj
            if length(x_vals) >= 2
                lo_x = x_vals[max(1, best_r_idx - 1)]
                hi_x = x_vals[min(length(x_vals), best_r_idx + 1)]
                if hi_x > lo_x
                    # Tighten upper/lower bounds to strictly feasible sub-interval if boundary crossed
                    _, _, ne_hi = _split_population_ne(hi_x, r, nw, nc)
                    if ne_hi / nw < min_rat - 1.0e-12
                        # Bisect feasibility boundary between x_best_r and hi_x
                        a_f, b_f = x_best_r, hi_x
                        for _ in 1:50
                            mid = 0.5 * (a_f + b_f)
                            _, _, ne_m = _split_population_ne(mid, r, nw, nc)
                            if ne_m / nw >= min_rat
                                a_f = mid
                            else
                                b_f = mid
                            end
                        end
                        hi_x = a_f
                    end
                    _, _, ne_lo = _split_population_ne(lo_x, r, nw, nc)
                    if ne_lo / nw < min_rat - 1.0e-12
                        a_f, b_f = lo_x, x_best_r
                        for _ in 1:50
                            mid = 0.5 * (a_f + b_f)
                            _, _, ne_m = _split_population_ne(mid, r, nw, nc)
                            if ne_m / nw >= min_rat
                                b_f = mid
                            else
                                a_f = mid
                            end
                        end
                        lo_x = b_f
                    end
                    if hi_x > lo_x + 1.0e-12
                        opt = optimize(
                            xv -> -_eval_adaptive_gain(adaptive_gain_fn, xv, r),
                            lo_x, hi_x, Brent(); abs_tol = 1.0e-10,
                        )
                        x_cand = clamp(Float64(Optim.minimizer(opt)), lo_x, hi_x)
                        _, _, ne_c = _split_population_ne(x_cand, r, nw, nc)
                        if ne_c / nw >= min_rat - 1.0e-10
                            g_cand = _eval_adaptive_gain(adaptive_gain_fn, x_cand, r)
                            if g_cand > obj_best_r
                                x_best_r = x_cand
                                obj_best_r = g_cand
                            end
                        end
                        # Also check exact boundary hi_x (often active optimum!)
                        _, _, ne_b = _split_population_ne(hi_x, r, nw, nc)
                        if ne_b / nw >= min_rat - 1.0e-10
                            g_b = _eval_adaptive_gain(adaptive_gain_fn, hi_x, r)
                            if g_b > obj_best_r
                                x_best_r = hi_x
                                obj_best_r = g_b
                            end
                        end
                    end
                end
            end

            if obj_best_r > best_obj
                best_obj = obj_best_r
                best_x = x_best_r
                best_r = r
                best_ne_stock, best_ne_ref, best_ne_comb = _split_population_ne(
                    best_x, best_r, nw, nc,
                )
                best_ratio = best_ne_comb / nw
            end
        end
    end

    if !any_feasible
        return BroodstockSplitResult(
            NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, nw, nc, min_rat, false, rows,
        )
    end

    return BroodstockSplitResult(
        best_x, best_r, (1.0 - best_r) * best_x, best_obj,
        best_ne_comb, best_ne_stock, best_ne_ref, best_ratio,
        nw, nc, min_rat, true, rows,
    )
end

# ==============================================================================
# 3. Dynamic Endogenous-Ne & Community-Guardrail Broodstock Optimisation
# ==============================================================================

"""
    DynamicBroodstockModel(; g1 = 1.60, g2 = 1.50, d0 = 0.20, alpha2 = 0.65,
                           q1 = 0.90, q2 = 0.90, allee_a = 0.16, allee_h = 0.22,
                           I0 = 1.15, beta_H = 0.85, delta = 1.00,
                           c1 = 0.35, c2 = 0.35, gamma_spillover = 0.85,
                           tau_R = 0.50, v_climate = 0.050, omega1_sq = 0.80,
                           V_E = 0.20, V_M = 0.002, V_A0 = 0.05,
                           lethal_equivalents = 3.14,
                           captive_tracking_boost = 0.25,
                           ne_wild_baseline = 200.0, ne_captive = 15.0,
                           x1_ref = 0.85, ne_floor = 2.0, ploidy = 2,
                           x1_0 = 0.85, x2_0 = 0.72, R0 = 0.85,
                           z1_0 = 0.0, F1_0 = 0.0, copersist_scale = 1.15,
                           horizon = 60.0, dt = 0.1)

Coupled 6-ODE eco-evolutionary-genetic shared-pool community model `(x1, x2, R, z1, V_A1, F1)`
uniting endogenous wild effective population size ``N_{e,w}(t) = \\max(N_{e,\\text{floor}},
N_{e,w0} \\cdot x_1(t) / x_{1,\\text{ref}})``, two-compartment Ryman–Laikre broodstock
dilution (`EffectivePopulationSize.ryman_laikre_ne`), Bulmer/drift additive-variance
erosion, lethal-equivalent inbreeding depression ``B F_1(t)``, shared-pool spillover
``c_{1,\\text{eff}} = c_1 + \\gamma x_{\\text{eff}}``, and co-occurring native persistence
`x2(t)` (with Holling-II Allee sink) under optional habitat/carrying-capacity co-intervention
`habitat_effort`.
"""
struct DynamicBroodstockModel
    g1::Float64
    g2::Float64
    d0::Float64
    alpha2::Float64
    q1::Float64
    q2::Float64
    allee_a::Float64
    allee_h::Float64
    I0::Float64
    beta_H::Float64
    delta::Float64
    c1::Float64
    c2::Float64
    gamma_spillover::Float64
    tau_R::Float64
    v_climate::Float64
    omega1_sq::Float64
    V_E::Float64
    V_M::Float64
    V_A0::Float64
    lethal_equivalents::Float64
    captive_tracking_boost::Float64
    ne_wild_baseline::Float64
    ne_captive::Float64
    x1_ref::Float64
    ne_floor::Float64
    ploidy::Int
    x1_0::Float64
    x2_0::Float64
    R0::Float64
    z1_0::Float64
    F1_0::Float64
    copersist_scale::Float64
    horizon::Float64
    dt::Float64

    function DynamicBroodstockModel(;
            g1::Real = 1.60,
            g2::Real = 1.50,
            d0::Real = 0.20,
            alpha2::Real = 0.65,
            q1::Real = 0.90,
            q2::Real = 0.90,
            allee_a::Real = 0.16,
            allee_h::Real = 0.22,
            I0::Real = 1.15,
            beta_H::Real = 0.85,
            delta::Real = 1.00,
            c1::Real = 0.35,
            c2::Real = 0.35,
            gamma_spillover::Real = 0.85,
            tau_R::Real = 0.50,
            v_climate::Real = 0.050,
            omega1_sq::Real = 0.80,
            V_E::Real = 0.20,
            V_M::Real = 0.002,
            V_A0::Real = 0.05,
            lethal_equivalents::Real = 3.14,
            captive_tracking_boost::Real = 0.25,
            ne_wild_baseline::Real = 200.0,
            ne_captive::Real = 15.0,
            x1_ref::Real = 0.85,
            ne_floor::Real = 2.0,
            ploidy::Integer = 2,
            x1_0::Real = 0.85,
            x2_0::Real = 0.72,
            R0::Real = 0.85,
            z1_0::Real = 0.0,
            F1_0::Real = 0.0,
            copersist_scale::Real = 1.15,
            horizon::Real = 60.0,
            dt::Real = 0.1,
        )
        f0 = _check_probability(F1_0, :F1_0)
        f0 < 1.0 || throw(AdaptationDomainError(:F1_0, F1_0, "must lie in [0, 1)"))
        return new(
            _check_positive(g1, :g1),
            _check_positive(g2, :g2),
            _check_nonnegative(d0, :d0),
            _check_nonnegative(alpha2, :alpha2),
            _check_nonnegative(q1, :q1),
            _check_nonnegative(q2, :q2),
            _check_nonnegative(allee_a, :allee_a),
            _check_positive(allee_h, :allee_h),
            _check_positive(I0, :I0),
            _check_nonnegative(beta_H, :beta_H),
            _check_positive(delta, :delta),
            _check_nonnegative(c1, :c1),
            _check_nonnegative(c2, :c2),
            _check_nonnegative(gamma_spillover, :gamma_spillover),
            _check_positive(tau_R, :tau_R),
            _check_finite(v_climate, :v_climate),
            _check_positive(omega1_sq, :omega1_sq),
            _check_nonnegative(V_E, :V_E),
            _check_nonnegative(V_M, :V_M),
            _check_nonnegative(V_A0, :V_A0),
            _check_nonnegative(lethal_equivalents, :lethal_equivalents),
            _check_nonnegative(captive_tracking_boost, :captive_tracking_boost),
            _check_positive(ne_wild_baseline, :ne_wild_baseline),
            _check_positive(ne_captive, :ne_captive),
            _check_positive(x1_ref, :x1_ref),
            _check_positive(ne_floor, :ne_floor),
            _check_ploidy(ploidy),
            _check_nonnegative(x1_0, :x1_0),
            _check_nonnegative(x2_0, :x2_0),
            _check_nonnegative(R0, :R0),
            _check_finite(z1_0, :z1_0),
            f0,
            _check_positive(copersist_scale, :copersist_scale),
            _check_positive(horizon, :horizon),
            _check_positive(dt, :dt),
        )
    end
end

"""
    DynamicBroodstockTrajectory

Coupled demographic–genetic–community trajectory returned by
[`simulate_dynamic_broodstock`](@ref), tracking focal abundance `x1`, co-occurring native
abundance `x2`, shared pool `R`, focal trait `z1`, additive genetic variance `V_A1`,
inbreeding `F1`, endogenous wild effective size `ne_wild`, combined two-compartment
Ryman–Laikre effective size `ne_combined`, realized harmonic `Ne`, heterozygosity retention,
and community co-persistence index.

Implements `Tables.jl` row and column access over time points.
"""
struct DynamicBroodstockTrajectory
    model::DynamicBroodstockModel
    t::Vector{Float64}
    x1::Vector{Float64}
    x2::Vector{Float64}
    R::Vector{Float64}
    z1::Vector{Float64}
    V_A1::Vector{Float64}
    F1::Vector{Float64}
    ne_wild::Vector{Float64}
    ne_combined::Vector{Float64}
    stocking_fraction::Float64
    refuge_fraction::Float64
    habitat_effort::Float64
    effective_captive_share::Float64
    final_x1::Float64
    final_x2::Float64
    final_R::Float64
    final_F1::Float64
    final_V_A1::Float64
    inbreeding_load::Float64
    static_combined_ne::Float64
    harmonic_combined_ne::Float64
    ne_ratio_static::Float64
    ne_ratio_harmonic::Float64
    heterozygosity_retention::Float64
    copersistence_index::Float64
end

function _dyn_broodstock_rhs(
        m::DynamicBroodstockModel,
        t::Float64,
        x1_in::Float64,
        x2_in::Float64,
        R_in::Float64,
        z1::Float64,
        VA1_in::Float64,
        F1_in::Float64,
        x_stock::Float64,
        r_refuge::Float64,
        uH::Float64,
    )
    x1 = max(0.0, x1_in)
    x2 = max(0.0, x2_in)
    R = max(0.0, R_in)
    VA1 = max(0.0, VA1_in)
    F1 = clamp(F1_in, 0.0, 0.9999)

    x_eff = (1.0 - r_refuge) * x_stock
    ne_w_t = max(m.ne_floor, m.ne_wild_baseline * (x1 / m.x1_ref))
    _, _, ne_c_raw = _split_population_ne(x_stock, r_refuge, ne_w_t, m.ne_captive)
    ne_comb = max(m.ne_floor, ne_c_raw)

    th = m.v_climate * t
    lag1 = th - z1
    load_lag = (lag1 * lag1) / (2.0 * m.omega1_sq)
    load_var = (VA1 + m.V_E) / (2.0 * m.omega1_sq)
    load_inb = m.lethal_equivalents * F1
    d1 = m.d0 + load_lag + load_var + load_inb

    s_nat = min(0.50, 0.15 + 0.008 * t)
    d2 = m.d0 + m.alpha2 * s_nat
    allee2 = m.allee_a > 0.0 ? (m.allee_a * x2 / (m.allee_h + x2)) : 0.0

    c1_eff = m.c1 + m.gamma_spillover * x_eff
    uptake = c1_eff * x1 + m.c2 * x2
    bulmer_loss = (VA1 * VA1) / (2.0 * (m.omega1_sq + VA1 + m.V_E))

    dx1 = x1 > 0.0 ? x1 * (m.g1 * R - d1 - m.q1 * x1) : 0.0
    dx2 = x2 > 0.0 ? (x2 * (m.g2 * R - d2 - m.q2 * x2) - allee2) : 0.0
    dR = ((m.I0 + m.beta_H * uH) - m.delta * R - uptake * R) / m.tau_R
    if x1 > 1.0e-8
        dz1 = ((VA1 / m.omega1_sq) + m.captive_tracking_boost * x_eff) * lag1
        dVA1 = m.V_M - VA1 / (m.ploidy * ne_comb) - bulmer_loss
        if VA1 <= 0.0 && dVA1 < 0.0
            dVA1 = 0.0
        end
        dF1 = (1.0 - F1) / (m.ploidy * ne_comb)
    else
        dz1 = 0.0
        dVA1 = 0.0
        dF1 = 0.0
    end
    return dx1, dx2, dR, dz1, dVA1, dF1, ne_w_t, ne_comb
end

"""
    simulate_dynamic_broodstock(model::DynamicBroodstockModel;
                                stocking_fraction = 0.0,
                                refuge_fraction = 0.0,
                                habitat_effort = 0.0,
                                dt = model.dt) -> DynamicBroodstockTrajectory

Integrate [`DynamicBroodstockModel`](@ref) via 4th-order Runge–Kutta for supportive
breeding stocking fraction `stocking_fraction ∈ [0, 1]`, unstocked wild split-refuge
fraction `refuge_fraction ∈ [0, 1)`, and habitat/carrying-capacity co-intervention
`habitat_effort >= 0`, recording endogenous wild ``N_{e,w}(x_1(t))``, combined
Ryman–Laikre ``N_{e,\\text{comb}}(t)``, harmonic mean ``N_e``, inbreeding ``F_1(t)``,
and co-occurring native persistence ``x_2(t)``.
"""
function simulate_dynamic_broodstock(
        model::DynamicBroodstockModel;
        stocking_fraction::Real = 0.0,
        refuge_fraction::Real = 0.0,
        habitat_effort::Real = 0.0,
        dt::Real = model.dt,
    )::DynamicBroodstockTrajectory
    x_stock = _check_probability(stocking_fraction, :stocking_fraction)
    r_ref = _check_nonnegative(refuge_fraction, :refuge_fraction)
    r_ref < 1.0 || throw(AdaptationDomainError(:refuge_fraction, refuge_fraction, "must lie in [0, 1)"))
    uH = _check_nonnegative(habitat_effort, :habitat_effort)
    h_req = _check_positive(dt, :dt)

    n_steps = max(1, ceil(Int, model.horizon / h_req))
    h = model.horizon / n_steps

    ts = Vector{Float64}(undef, n_steps + 1)
    x1s = Vector{Float64}(undef, n_steps + 1)
    x2s = Vector{Float64}(undef, n_steps + 1)
    Rs = Vector{Float64}(undef, n_steps + 1)
    z1s = Vector{Float64}(undef, n_steps + 1)
    VAs = Vector{Float64}(undef, n_steps + 1)
    F1s = Vector{Float64}(undef, n_steps + 1)
    news = Vector{Float64}(undef, n_steps + 1)
    necs = Vector{Float64}(undef, n_steps + 1)

    x1 = model.x1_0
    x2 = model.x2_0
    R = model.R0
    z1 = model.z1_0
    VA1 = model.V_A0
    F1 = model.F1_0

    for step in 0:n_steps
        t = step * h
        idx = step + 1
        k1x1, k1x2, k1R, k1z, k1va, k1F, ne_w_t, ne_c_t = _dyn_broodstock_rhs(
            model, t, x1, x2, R, z1, VA1, F1, x_stock, r_ref, uH,
        )
        ts[idx] = t
        x1s[idx] = x1
        x2s[idx] = x2
        Rs[idx] = R
        z1s[idx] = z1
        VAs[idx] = VA1
        F1s[idx] = F1
        news[idx] = ne_w_t
        necs[idx] = ne_c_t

        step == n_steps && break

        k2x1, k2x2, k2R, k2z, k2va, k2F, _, _ = _dyn_broodstock_rhs(
            model, t + 0.5 * h,
            max(0.0, x1 + 0.5 * h * k1x1),
            max(0.0, x2 + 0.5 * h * k1x2),
            max(0.0, R + 0.5 * h * k1R),
            z1 + 0.5 * h * k1z,
            max(0.0, VA1 + 0.5 * h * k1va),
            clamp(F1 + 0.5 * h * k1F, 0.0, 1.0),
            x_stock, r_ref, uH,
        )
        k3x1, k3x2, k3R, k3z, k3va, k3F, _, _ = _dyn_broodstock_rhs(
            model, t + 0.5 * h,
            max(0.0, x1 + 0.5 * h * k2x1),
            max(0.0, x2 + 0.5 * h * k2x2),
            max(0.0, R + 0.5 * h * k2R),
            z1 + 0.5 * h * k2z,
            max(0.0, VA1 + 0.5 * h * k2va),
            clamp(F1 + 0.5 * h * k2F, 0.0, 1.0),
            x_stock, r_ref, uH,
        )
        k4x1, k4x2, k4R, k4z, k4va, k4F, _, _ = _dyn_broodstock_rhs(
            model, t + h,
            max(0.0, x1 + h * k3x1),
            max(0.0, x2 + h * k3x2),
            max(0.0, R + h * k3R),
            z1 + h * k3z,
            max(0.0, VA1 + h * k3va),
            clamp(F1 + h * k3F, 0.0, 1.0),
            x_stock, r_ref, uH,
        )

        x1 = max(0.0, x1 + (h / 6.0) * (k1x1 + 2.0 * k2x1 + 2.0 * k3x1 + k4x1))
        x2 = max(0.0, x2 + (h / 6.0) * (k1x2 + 2.0 * k2x2 + 2.0 * k3x2 + k4x2))
        R = max(0.0, R + (h / 6.0) * (k1R + 2.0 * k2R + 2.0 * k3R + k4R))
        z1 = z1 + (h / 6.0) * (k1z + 2.0 * k2z + 2.0 * k3z + k4z)
        VA1 = max(0.0, VA1 + (h / 6.0) * (k1va + 2.0 * k2va + 2.0 * k3va + k4va))
        F1 = clamp(F1 + (h / 6.0) * (k1F + 2.0 * k2F + 2.0 * k3F + k4F), 0.0, 1.0)
    end

    # Time-averaged harmonic combined Ne over [0, horizon] via trapezoidal rule on 1 / Ne(t)
    inv_ne_int = 0.0
    @inbounds for i in 1:n_steps
        inv_ne_int += 0.5 * (1.0 / necs[i] + 1.0 / necs[i + 1]) * (ts[i + 1] - ts[i])
    end
    ne_harm = inv_ne_int > 0.0 ? (model.horizon / inv_ne_int) : model.ne_wild_baseline
    _, _, ne_static = _split_population_ne(x_stock, r_ref, model.ne_wild_baseline, model.ne_captive)

    het_ret = clamp(1.0 - F1s[end], 0.0, 1.0)
    copersist = clamp(min(x1s[end], x2s[end]) / model.copersist_scale, 0.0, 1.0)

    return DynamicBroodstockTrajectory(
        model, ts, x1s, x2s, Rs, z1s, VAs, F1s, news, necs,
        x_stock, r_ref, uH, (1.0 - r_ref) * x_stock,
        x1s[end], x2s[end], Rs[end], F1s[end], VAs[end],
        model.lethal_equivalents * F1s[end],
        ne_static, ne_harm,
        ne_static / model.ne_wild_baseline,
        ne_harm / model.ne_wild_baseline,
        het_ret, copersist,
    )
end

const _DYN_BROODSTOCK_GRID_NAMES = (
    :habitat_effort, :refuge_fraction, :stocking_fraction, :effective_captive_share,
    :static_combined_ne, :harmonic_combined_ne, :ne_ratio_harmonic,
    :final_inbreeding, :final_focal_abundance, :final_native_abundance,
    :copersistence_index, :objective, :genetic_ok, :community_ok, :feasible,
)

const _DYN_BROODSTOCK_GRID_ROW = NamedTuple{
    _DYN_BROODSTOCK_GRID_NAMES,
    Tuple{
        Float64, Float64, Float64, Float64,
        Float64, Float64, Float64,
        Float64, Float64, Float64,
        Float64, Float64, Bool, Bool, Bool,
    },
}

"""
    DynamicBroodstockSplitResult

Joint optimal broodstock split `(optimal_stocking_fraction, optimal_refuge_fraction,
optimal_habitat_effort)` returned by [`dynamic_broodstock_split`](@ref), enforcing both
endogenous-``N_e`` Ryman–Laikre genetic guardrails (`harmonic_combined_ne / baseline_ne_wild
>= min_ne_ratio` and `final_inbreeding <= max_inbreeding`) and community-persistence
guardrails (`final_native_abundance >= min_native_abundance`, `final_focal_abundance >=
min_focal_abundance`, `copersistence_index >= min_copersistence`, plus any custom
`community_guardrail`).

Implements `Tables.jl` row and column access over `grid`.
"""
struct DynamicBroodstockSplitResult
    optimal_stocking_fraction::Float64
    optimal_refuge_fraction::Float64
    optimal_habitat_effort::Float64
    effective_captive_share::Float64
    optimal_objective::Float64
    static_combined_ne::Float64
    harmonic_combined_ne::Float64
    ne_ratio_static::Float64
    ne_ratio_harmonic::Float64
    final_inbreeding::Float64
    final_focal_abundance::Float64
    final_native_abundance::Float64
    copersistence_index::Float64
    baseline_ne_wild::Float64
    ne_captive::Float64
    min_ne_ratio::Float64
    max_inbreeding::Float64
    min_native_abundance::Float64
    min_copersistence::Float64
    feasible::Bool
    optimal_trajectory::Union{Nothing, DynamicBroodstockTrajectory}
    grid::Vector{_DYN_BROODSTOCK_GRID_ROW}
end

function _validate_dyn_grids(
        min_ne_ratio::Real, max_inbreeding::Real,
        min_native_abundance::Real, min_focal_abundance::Real, min_copersistence::Real,
        refuge_fractions::AbstractVector{<:Real},
        stocking_grid::AbstractVector{<:Real},
        habitat_efforts::AbstractVector{<:Real},
    )
    min_rat = _check_positive(min_ne_ratio, :min_ne_ratio)
    max_F = _check_probability(max_inbreeding, :max_inbreeding)
    min_nat = _check_nonnegative(min_native_abundance, :min_native_abundance)
    min_foc = _check_nonnegative(min_focal_abundance, :min_focal_abundance)
    min_cop = _check_nonnegative(min_copersistence, :min_copersistence)
    isempty(refuge_fractions) &&
        throw(AdaptationDomainError(:refuge_fractions, refuge_fractions, "must be non-empty"))
    isempty(stocking_grid) &&
        throw(AdaptationDomainError(:stocking_grid, stocking_grid, "must be non-empty"))
    isempty(habitat_efforts) &&
        throw(AdaptationDomainError(:habitat_efforts, habitat_efforts, "must be non-empty"))

    r_vals = Float64[]
    for r in refuge_fractions
        rf = _check_nonnegative(r, :refuge_fractions)
        rf < 1.0 || throw(AdaptationDomainError(:refuge_fractions, r, "must lie in [0, 1)"))
        push!(r_vals, rf)
    end
    x_vals = Float64[_check_probability(x, :stocking_grid) for x in stocking_grid]
    uH_vals = Float64[_check_nonnegative(u, :habitat_efforts) for u in habitat_efforts]
    return min_rat, max_F, min_nat, min_foc, min_cop, r_vals, x_vals, uH_vals
end

"""
    dynamic_broodstock_split(model::DynamicBroodstockModel;
                             objective_fn = nothing,
                             min_ne_ratio = 0.5,
                             max_inbreeding = 0.35,
                             min_native_abundance = 0.1,
                             min_focal_abundance = 0.1,
                             min_copersistence = 0.0,
                             community_guardrail = nothing,
                             refuge_fractions = 0.0:0.1:0.7,
                             stocking_grid = 0.0:0.05:0.95,
                             habitat_efforts = [0.0],
                             dt = model.dt) -> DynamicBroodstockSplitResult
    dynamic_broodstock_split(sim_fn::Function, baseline_ne_wild::Real, ne_captive::Real;
                             objective_fn = nothing,
                             min_ne_ratio = 0.5,
                             max_inbreeding = 0.35,
                             min_native_abundance = 0.0,
                             min_focal_abundance = 0.0,
                             min_copersistence = 0.0,
                             community_guardrail = nothing,
                             refuge_fractions = 0.0:0.1:0.7,
                             stocking_grid = 0.0:0.05:0.95,
                             habitat_efforts = [0.0]) -> DynamicBroodstockSplitResult

Jointly optimise captive stocking fraction `x ∈ [0, 1]`, unstocked wild split-refuge
fraction `r ∈ [0, 1)`, and optional habitat/carrying-capacity co-intervention
`uH ∈ habitat_efforts` under **endogenous demographic–genetic Ryman–Laikre feedback**
``N_{e,w}(x_1(t))`` and **joint genetic + community-persistence guardrails**:

1. **Genetic guardrail**: realized time-averaged harmonic combined effective population size
   satisfies ``N_{e,\\text{harm}}(x, r, u_H) / N_{e,w0} \\ge \\text{min\\_ne\\_ratio}`` AND
   final inbreeding satisfies ``F_1(T) \\le \\text{max\\_inbreeding}``.
2. **Community-persistence guardrail**: final co-occurring native abundance
   ``x_2(T) \\ge \\text{min\\_native\\_abundance}``, final focal abundance
   ``x_1(T) \\ge \\text{min\\_focal\\_abundance}``, co-persistence index
   ``D \\ge \\text{min\\_copersistence}``, plus any optional custom predicate
   `community_guardrail(traj)::Bool`.

The second method accepts any custom simulator callback `sim_fn(x, r, uH)` (or `sim_fn(x, r)`)
returning a `NamedTuple` with fields `harmonic_ne` (or `ne_harmonic`), `final_inbreeding`
(or `F1`), `final_focal` (or `x1`), `final_native` (or `x2`), and `copersistence` (or
`copersist_D`).
"""
function dynamic_broodstock_split(
        model::DynamicBroodstockModel;
        objective_fn = nothing,
        min_ne_ratio::Real = 0.5,
        max_inbreeding::Real = 0.35,
        min_native_abundance::Real = 0.1,
        min_focal_abundance::Real = 0.1,
        min_copersistence::Real = 0.0,
        community_guardrail = nothing,
        refuge_fractions::AbstractVector{<:Real} = 0.0:0.1:0.7,
        stocking_grid::AbstractVector{<:Real} = 0.0:0.05:0.95,
        habitat_efforts::AbstractVector{<:Real} = Float64[0.0],
        dt::Real = model.dt,
    )::DynamicBroodstockSplitResult
    min_rat, max_F, min_nat, min_foc, min_cop, r_vals, x_vals, uH_vals = _validate_dyn_grids(
        min_ne_ratio, max_inbreeding, min_native_abundance, min_focal_abundance,
        min_copersistence, refuge_fractions, stocking_grid, habitat_efforts,
    )
    h = _check_positive(dt, :dt)

    rows = Vector{_DYN_BROODSTOCK_GRID_ROW}()
    sizehint!(rows, length(uH_vals) * length(r_vals) * length(x_vals))

    best_obj = -Inf
    best_traj::Union{Nothing, DynamicBroodstockTrajectory} = nothing
    any_feasible = false

    for uH in uH_vals
        for r in r_vals
            for x in x_vals
                traj = simulate_dynamic_broodstock(
                    model; stocking_fraction = x, refuge_fraction = r,
                    habitat_effort = uH, dt = h,
                )
                gen_ok = (traj.ne_ratio_harmonic >= min_rat - 1.0e-12) &&
                    (traj.final_F1 <= max_F + 1.0e-12)
                comm_base = (traj.final_x2 >= min_nat - 1.0e-12) &&
                    (traj.final_x1 >= min_foc - 1.0e-12) &&
                    (traj.copersistence_index >= min_cop - 1.0e-12)
                comm_extra = community_guardrail === nothing ? true :
                    Bool(community_guardrail(traj))
                comm_ok = comm_base && comm_extra
                feas = gen_ok && comm_ok
                obj = objective_fn === nothing ? traj.copersistence_index :
                    Float64(objective_fn(traj))

                push!(
                    rows,
                    NamedTuple{_DYN_BROODSTOCK_GRID_NAMES}(
                        (
                            uH, r, x, traj.effective_captive_share,
                            traj.static_combined_ne, traj.harmonic_combined_ne,
                            traj.ne_ratio_harmonic, traj.final_F1,
                            traj.final_x1, traj.final_x2,
                            traj.copersistence_index, obj, gen_ok, comm_ok, feas,
                        ),
                    ),
                )
                if feas && obj > best_obj
                    any_feasible = true
                    best_obj = obj
                    best_traj = traj
                end
            end
        end
    end

    if !any_feasible || best_traj === nothing
        return DynamicBroodstockSplitResult(
            NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN,
            model.ne_wild_baseline, model.ne_captive,
            min_rat, max_F, min_nat, min_cop, false, nothing, rows,
        )
    end

    bt = best_traj
    return DynamicBroodstockSplitResult(
        bt.stocking_fraction, bt.refuge_fraction, bt.habitat_effort,
        bt.effective_captive_share, best_obj,
        bt.static_combined_ne, bt.harmonic_combined_ne,
        bt.ne_ratio_static, bt.ne_ratio_harmonic,
        bt.final_F1, bt.final_x1, bt.final_x2, bt.copersistence_index,
        model.ne_wild_baseline, model.ne_captive,
        min_rat, max_F, min_nat, min_cop, true, bt, rows,
    )
end

function _eval_custom_sim(sim_fn::Function, x::Float64, r::Float64, uH::Float64)
    if applicable(sim_fn, x, r, uH)
        return sim_fn(x, r, uH)
    end
    return sim_fn(x, r)
end

function _extract_num(obj, k1::Symbol, k2::Symbol, default_val::Float64)::Float64
    if hasproperty(obj, k1)
        return Float64(getproperty(obj, k1))
    elseif hasproperty(obj, k2)
        return Float64(getproperty(obj, k2))
    end
    return default_val
end

function dynamic_broodstock_split(
        sim_fn::Function,
        baseline_ne_wild::Real,
        ne_captive::Real;
        objective_fn = nothing,
        min_ne_ratio::Real = 0.5,
        max_inbreeding::Real = 0.35,
        min_native_abundance::Real = 0.0,
        min_focal_abundance::Real = 0.0,
        min_copersistence::Real = 0.0,
        community_guardrail = nothing,
        refuge_fractions::AbstractVector{<:Real} = 0.0:0.1:0.7,
        stocking_grid::AbstractVector{<:Real} = 0.0:0.05:0.95,
        habitat_efforts::AbstractVector{<:Real} = Float64[0.0],
    )::DynamicBroodstockSplitResult
    nw = _check_positive(baseline_ne_wild, :baseline_ne_wild)
    nc = _check_positive(ne_captive, :ne_captive)
    min_rat, max_F, min_nat, min_foc, min_cop, r_vals, x_vals, uH_vals = _validate_dyn_grids(
        min_ne_ratio, max_inbreeding, min_native_abundance, min_focal_abundance,
        min_copersistence, refuge_fractions, stocking_grid, habitat_efforts,
    )

    rows = Vector{_DYN_BROODSTOCK_GRID_ROW}()
    sizehint!(rows, length(uH_vals) * length(r_vals) * length(x_vals))

    best_obj = -Inf
    best_x = NaN
    best_r = NaN
    best_uH = NaN
    best_ne_st = NaN
    best_ne_h = NaN
    best_F = NaN
    best_x1 = NaN
    best_x2 = NaN
    best_cop = NaN
    any_feasible = false

    for uH in uH_vals
        for r in r_vals
            for x in x_vals
                res = _eval_custom_sim(sim_fn, x, r, uH)
                _, _, ne_st = _split_population_ne(x, r, nw, nc)
                ne_h = _extract_num(res, :harmonic_ne, :ne_harmonic, ne_st)
                F_end = _extract_num(res, :final_inbreeding, :F1, 0.0)
                x1_end = _extract_num(res, :final_focal, :x1, 1.0)
                x2_end = _extract_num(res, :final_native, :x2, 1.0)
                cop = _extract_num(res, :copersistence, :copersist_D, min(x1_end, x2_end))
                rat_h = ne_h / nw

                gen_ok = (rat_h >= min_rat - 1.0e-12) && (F_end <= max_F + 1.0e-12)
                comm_base = (x2_end >= min_nat - 1.0e-12) &&
                    (x1_end >= min_foc - 1.0e-12) &&
                    (cop >= min_cop - 1.0e-12)
                comm_extra = community_guardrail === nothing ? true :
                    Bool(community_guardrail(res))
                comm_ok = comm_base && comm_extra
                feas = gen_ok && comm_ok
                obj = objective_fn === nothing ? cop : Float64(objective_fn(res))

                push!(
                    rows,
                    NamedTuple{_DYN_BROODSTOCK_GRID_NAMES}(
                        (
                            uH, r, x, (1.0 - r) * x,
                            ne_st, ne_h, rat_h, F_end, x1_end, x2_end, cop, obj,
                            gen_ok, comm_ok, feas,
                        ),
                    ),
                )
                if feas && obj > best_obj
                    any_feasible = true
                    best_obj = obj
                    best_x = x
                    best_r = r
                    best_uH = uH
                    best_ne_st = ne_st
                    best_ne_h = ne_h
                    best_F = F_end
                    best_x1 = x1_end
                    best_x2 = x2_end
                    best_cop = cop
                end
            end
        end
    end

    if !any_feasible
        return DynamicBroodstockSplitResult(
            NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN,
            nw, nc, min_rat, max_F, min_nat, min_cop, false, nothing, rows,
        )
    end

    return DynamicBroodstockSplitResult(
        best_x, best_r, best_uH, (1.0 - best_r) * best_x, best_obj,
        best_ne_st, best_ne_h, best_ne_st / nw, best_ne_h / nw,
        best_F, best_x1, best_x2, best_cop,
        nw, nc, min_rat, max_F, min_nat, min_cop, true, nothing, rows,
    )
end
