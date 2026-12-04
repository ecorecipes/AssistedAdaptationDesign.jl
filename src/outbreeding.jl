# Outbreeding depression and hybrid breakdown:
# 1. Lynch (1991) / Mather & Jinks (1982) joint additive-dominance-epistasis line-cross model
#    with exact recombination coefficients for P1, P2, F1, F2, BC1, BC2, F3, Fn.
# 2. Orr (1995) / Turelli & Orr (2000) Dobzhansky-Muller incompatibility (DMI) snowball,
#    generation breakdown scores, and exact two-locus multi-generation purging dynamics.

# ==============================================================================
# 1. Lynch (1991) Additive-Dominance-Epistasis Line-Cross Model
# ==============================================================================

"""
    LynchEpistasisModel(z0, a, d, aa, ad, dd; recombination_rate = 0.5,
                        metric = :F_infinity)

Six-parameter quantitative-genetic line-cross epistasis model (Mather & Jinks 1982; Lynch
1991; Lynch & Walsh 1998 Table 9.4) capturing additive divergence (`a`), dominance/heterosis
(`d`), and digenic epistasis (`aa`, `ad`, `dd`) between two divergent parental populations
`P1` and `P2`.

Under the default `metric = :F_infinity` (with unlinked loci `recombination_rate = 0.5`):
- `z(P1)  = z0 + a + aa`
- `z(P2)  = z0 - a + aa`  (midparent ``\\bar{P} = z_0 + aa``)
- `z(F1)  = z0 + d + dd`  (``F_1`` heterosis when ``d + dd > aa``)
- `z(F2)  = z0 + (1/2) d + (1/4) dd`  (``F_2`` hybrid breakdown when ``aa > d/2 + dd/4``)
- `z(BC1) = z0 + (1/2) a + (1/2) d + (1/4) aa + (1/4) ad + (1/4) dd`
- `z(BC2) = z0 - (1/2) a + (1/2) d + (1/4) aa - (1/4) ad + (1/4) dd`

When `recombination_rate` ``c \\in [0, 0.5)``, exact linked two-locus gametic disequilibrium
coefficients are computed for `:F2`, `:BC1`, `:BC2`, `:F3`, and `:Fn`. Set `metric = :F2`
to use the centred ``F_2`` parameterisation of Lynch (1991, Table 1) with source index
``\\theta_S = 2 S - 1`` and hybridity index ``\\theta_H = 2 H - 1``.
"""
struct LynchEpistasisModel
    z0::Float64
    a::Float64
    d::Float64
    aa::Float64
    ad::Float64
    dd::Float64
    recombination_rate::Float64
    metric::Symbol
    function LynchEpistasisModel(
            z0::Real, a::Real, d::Real, aa::Real, ad::Real, dd::Real;
            recombination_rate::Real = 0.5,
            metric::Symbol = :F_infinity,
        )
        c = _check_nonnegative(recombination_rate, :recombination_rate)
        c <= 0.5 || throw(
            AdaptationDomainError(
                :recombination_rate, recombination_rate,
                "recombination rate must lie in [0, 0.5]",
            ),
        )
        metric in (:F_infinity, :F2) || throw(
            AdaptationDomainError(
                :metric, metric,
                "metric must be :F_infinity or :F2",
            ),
        )
        return new(
            _check_finite(z0, :z0),
            _check_finite(a, :a),
            _check_finite(d, :d),
            _check_finite(aa, :aa),
            _check_finite(ad, :ad),
            _check_finite(dd, :dd),
            c,
            metric,
        )
    end
end

function LynchEpistasisModel(;
        z0::Real, a::Real = 0.0, d::Real = 0.0, aa::Real = 0.0,
        ad::Real = 0.0, dd::Real = 0.0,
        recombination_rate::Real = 0.5, metric::Symbol = :F_infinity,
    )
    return LynchEpistasisModel(z0, a, d, aa, ad, dd; recombination_rate, metric)
end

# Exact 5-state two-locus selfing Markov chain from F1 (coupling double heterozygote AB/ab):
# States: [AABB+aabb, AAbb+aaBB, AB/ab, Ab/aB, single_het]
function _two_locus_selfing_expectations(n::Int, c::Float64)
    # n = 1 is F1, n = 2 is F2, n = 3 is F3, ...
    st = Float64[0.0, 0.0, 1.0, 0.0, 0.0]
    p_c2 = 0.5 * (1.0 - c)^2
    p_r2 = 0.5 * c^2
    p_sh = 2.0 * c * (1.0 - c)
    for _ in 2:n
        s1, s2, s3, s4, s5 = st
        st1 = s1 + 0.25 * s5 + p_c2 * s3 + p_r2 * s4
        st2 = s2 + 0.25 * s5 + p_r2 * s3 + p_c2 * s4
        st3 = p_c2 * s3 + p_r2 * s4
        st4 = p_r2 * s3 + p_c2 * s4
        st5 = 0.5 * s5 + p_sh * (s3 + s4)
        st = Float64[st1, st2, st3, st4, st5]
    end
    e_aa = st[1] - st[2]
    e_d = st[3] + st[4] + 0.5 * st[5]
    e_dd = st[3] + st[4]
    return (e_d, e_aa, e_dd)
end

"""
    lynch_coefficients(gen::Symbol; n = 4, recombination_rate = 0.5,
                       mating = :selfing, metric = :F_infinity) -> NTuple{6, Float64}

Return the exact 6-element design-matrix row `(c_z0, c_a, c_d, c_aa, c_ad, c_dd)` for line
or hybrid generation `gen ∈ (:P1, :P2, :F1, :F2, :BC1, :BC2, :F3, :Fn)`.

For `:Fn`, `n` specifies the filial generation index (`n >= 1`, default `4`). Under
`mating = :selfing` (default, matching Lynch & Walsh 1998 Table 9.4), heterozygosity decays
geometrically as ``2^{-(n-1)}``; under `mating = :random`, heterozygosity remains at ``1/2``
for ``n \\ge 2`` while linked two-locus parental disequilibrium decays as
``(1 - 2c)(1 - c)^{n-2}``.
"""
function lynch_coefficients(
        gen::Symbol;
        n::Integer = 4,
        recombination_rate::Real = 0.5,
        mating::Symbol = :selfing,
        metric::Symbol = :F_infinity,
    )::NTuple{6, Float64}
    c = _check_nonnegative(recombination_rate, :recombination_rate)
    c <= 0.5 || throw(
        AdaptationDomainError(
            :recombination_rate, recombination_rate,
            "recombination rate must lie in [0, 0.5]",
        ),
    )
    mating in (:selfing, :random) || throw(
        AdaptationDomainError(:mating, mating, "mating must be :selfing or :random"),
    )
    metric in (:F_infinity, :F2) || throw(
        AdaptationDomainError(:metric, metric, "metric must be :F_infinity or :F2"),
    )
    nf = Int(n)
    nf >= 1 || throw(AdaptationDomainError(:n, n, "generation index n must be >= 1"))

    if metric === :F2
        # Lynch (1991) Table 1 F2-centred metric: theta_S = 2S - 1, theta_H = 2H - 1
        S, H = if gen === :P1
            (1.0, 0.0)
        elseif gen === :P2
            (0.0, 0.0)
        elseif gen === :F1
            (0.5, 1.0)
        elseif gen === :F2
            (0.5, 0.5)
        elseif gen === :BC1
            (0.75, 0.5)
        elseif gen === :BC2
            (0.25, 0.5)
        elseif gen === :F3
            (0.5, mating === :selfing ? 0.25 : 0.5)
        elseif gen === :Fn
            (0.5, mating === :selfing ? 0.5^(nf - 1) : (nf == 1 ? 1.0 : 0.5))
        else
            throw(
                AdaptationDomainError(
                    :gen, gen,
                    "gen must be one of :P1, :P2, :F1, :F2, :BC1, :BC2, :F3, :Fn",
                ),
            )
        end
        th_S = 2.0 * S - 1.0
        th_H = 2.0 * H - 1.0
        return (1.0, th_S, th_H, th_S * th_S, th_S * th_H, th_H * th_H)
    end

    # Exact F_infinity metric (Mather & Jinks 1982; Lynch & Walsh 1998 Table 9.4)
    # with exact two-locus linkage recombination rate c.
    if gen === :P1
        return (1.0, 1.0, 0.0, 1.0, 0.0, 0.0)
    elseif gen === :P2
        return (1.0, -1.0, 0.0, 1.0, 0.0, 0.0)
    elseif gen === :F1
        return (1.0, 0.0, 1.0, 0.0, 0.0, 1.0)
    elseif gen === :F2
        r = 1.0 - 2.0 * c
        return (1.0, 0.0, 0.5, 0.5 * r, 0.0, 0.25 * (1.0 + r * r))
    elseif gen === :BC1
        return (1.0, 0.5, 0.5, 0.5 * (1.0 - c), 0.5 * c, 0.5 * (1.0 - c))
    elseif gen === :BC2
        return (1.0, -0.5, 0.5, 0.5 * (1.0 - c), -0.5 * c, 0.5 * (1.0 - c))
    elseif gen === :F3
        if mating === :selfing
            e_d, e_aa, e_dd = _two_locus_selfing_expectations(3, c)
            return (1.0, 0.0, e_d, e_aa, 0.0, e_dd)
        else
            r = (1.0 - 2.0 * c) * (1.0 - c)
            return (1.0, 0.0, 0.5, 0.5 * r, 0.0, 0.25 * (1.0 + r * r))
        end
    elseif gen === :Fn
        if nf == 1
            return (1.0, 0.0, 1.0, 0.0, 0.0, 1.0)
        elseif mating === :selfing
            e_d, e_aa, e_dd = _two_locus_selfing_expectations(nf, c)
            return (1.0, 0.0, e_d, e_aa, 0.0, e_dd)
        else
            r = (1.0 - 2.0 * c) * (1.0 - c)^(nf - 2)
            return (1.0, 0.0, 0.5, 0.5 * r, 0.0, 0.25 * (1.0 + r * r))
        end
    else
        throw(
            AdaptationDomainError(
                :gen, gen,
                "gen must be one of :P1, :P2, :F1, :F2, :BC1, :BC2, :F3, :Fn",
            ),
        )
    end
end

"""
    hybrid_generation_mean(model::LynchEpistasisModel, gen::Symbol;
                           n = 4, mating = :selfing) -> Float64

Evaluate the expected phenotypic or fitness mean of line/hybrid generation
`gen ∈ (:P1, :P2, :F1, :F2, :BC1, :BC2, :F3, :Fn)` under `model`.
"""
function hybrid_generation_mean(
        model::LynchEpistasisModel, gen::Symbol;
        n::Integer = 4, mating::Symbol = :selfing,
    )::Float64
    c0, ca, cd, caa, cad, cdd = lynch_coefficients(
        gen; n, recombination_rate = model.recombination_rate, mating, metric = model.metric,
    )
    return c0 * model.z0 + ca * model.a + cd * model.d +
        caa * model.aa + cad * model.ad + cdd * model.dd
end

"""
    LynchFitResult

Weighted least-squares joint-scaling fit of a [`LynchEpistasisModel`](@ref) to observed
line-cross means and standard errors (Lynch 1991; Mather & Jinks 1982).
"""
struct LynchFitResult
    model::LynchEpistasisModel
    se::Vector{Float64}
    generations::Vector{Symbol}
    observed::Vector{Float64}
    predicted::Vector{Float64}
    residuals::Vector{Float64}
    chi_squared::Float64
    df::Int
    p_value::Float64
    f1_heterosis::Float64
    f2_breakdown::Float64
end

"""
    fit_lynch_epistasis(generations::AbstractVector{Symbol},
                        means::AbstractVector{<:Real},
                        ses::AbstractVector{<:Real};
                        recombination_rate = 0.5, mating = :selfing,
                        metric = :F_infinity, n_fn = 4,
                        epistasis = true) -> LynchFitResult

Fit a [`LynchEpistasisModel`](@ref) to observed line-cross `means` and standard errors `ses`
via exact weighted least squares (``\\mathbf{W} = \\operatorname{diag}(1 / \\text{SE}_i^2)``).
Set `epistasis = false` to fit the 3-parameter additive–dominance null model (`aa = ad = dd = 0`)
and perform the classical Mather–Jinks / Lynch joint-scaling ``\\chi^2`` goodness-of-fit test
for outbreeding epistasis.
"""
function fit_lynch_epistasis(
        generations::AbstractVector{Symbol},
        means::AbstractVector{<:Real},
        ses::AbstractVector{<:Real};
        recombination_rate::Real = 0.5,
        mating::Symbol = :selfing,
        metric::Symbol = :F_infinity,
        n_fn::Integer = 4,
        epistasis::Bool = true,
    )::LynchFitResult
    k = length(generations)
    (length(means) == k && length(ses) == k) ||
        throw(DimensionMismatch("generations, means, and ses must have identical length"))
    p_fit = epistasis ? 6 : 3
    k >= p_fit || throw(
        AdaptationDomainError(
            :generations, k,
            "need at least $p_fit line-cross generations to fit $(epistasis ? "full epistasis" : "additive-dominance") model",
        ),
    )
    y = Float64[_check_finite(x, :means) for x in means]
    s = Float64[_check_positive(x, :ses) for x in ses]
    w = 1.0 ./ (s .^ 2)

    X_full = Matrix{Float64}(undef, k, 6)
    for (i, g) in enumerate(generations)
        row = lynch_coefficients(g; n = n_fn, recombination_rate, mating, metric)
        for j in 1:6
            X_full[i, j] = row[j]
        end
    end
    X = epistasis ? X_full : X_full[:, 1:3]
    XtW = transpose(X) * Diagonal(w)
    Info = Symmetric(0.5 .* (XtW * X .+ transpose(XtW * X)))
    eigmin(Info) > 1.0e-12 || throw(
        AdaptationDomainError(
            :generations, generations,
            "supplied generations do not identify all $p_fit model parameters",
        ),
    )
    F_info = cholesky(Info)
    beta_sub = F_info \ (XtW * y)
    cov_sub = inv(F_info)

    params = zeros(Float64, 6)
    param_se = zeros(Float64, 6)
    for j in 1:p_fit
        params[j] = beta_sub[j]
        param_se[j] = sqrt(max(0.0, cov_sub[j, j]))
    end
    mod = LynchEpistasisModel(
        params[1], params[2], params[3], params[4], params[5], params[6];
        recombination_rate, metric,
    )
    pred = X * beta_sub
    res = y .- pred
    chi2 = sum(w[i] * res[i]^2 for i in 1:k)
    df = k - p_fit
    pval = df > 0 ? ccdf(Chisq(df), chi2) : NaN
    midparent = 0.5 * (hybrid_generation_mean(mod, :P1) + hybrid_generation_mean(mod, :P2))
    f1_het = hybrid_generation_mean(mod, :F1) - midparent
    f2_brk = midparent - hybrid_generation_mean(mod, :F2)
    return LynchFitResult(
        mod, param_se, collect(Symbol, generations), y, pred, res, chi2, df, pval,
        f1_het, f2_brk,
    )
end

# ==============================================================================
# 2. Dobzhansky-Muller Incompatibility (DMI) Model (Orr 1995; Turelli & Orr 2000)
# ==============================================================================

"""
    DMIModel(; K = 20.0, p_dmi = 0.02, n_incompatibilities = nothing,
             h0 = 0.0, h1 = 0.5, h2 = 1.0, s = 0.1,
             recombination_rate = 0.5)

Orr (1995) and Turelli & Orr (2000) two-locus & polygenic Dobzhansky–Muller incompatibility
(DMI) model of hybrid breakdown between two divergent parental populations separated by `K`
fixed substitutions.

- Expected number of pairwise incompatibilities follows Orr's (1995) quadratic snowball
  ``I(K) = \\frac{1}{2} p_{\\text{DMI}} K (K - 1)`` unless `n_incompatibilities` is specified
  explicitly (for example `n_incompatibilities = 1.0` for a single two-locus DMI).
- Dominance/severity parameters `h0, h1, h2 ∈ [0, 1]` weight doubly heterozygous (``H_0: AaBb``),
  heterozygous–homozygous (``H_1: AABb, AaBB``), and doubly homozygous (``H_2: AABB``)
  derived-derived incompatibilities, respectively.
- `s >= 0` is the per-incompatibility selection intensity such that an individual with
  breakdown score ``S`` has multiplicative relative fitness ``w = \\exp(-s S)``.
- `recombination_rate` ``c \\in (0, 0.5]`` is the pairwise recombination fraction between
  interacting loci (default `0.5`, unlinked).
"""
struct DMIModel
    K::Float64
    p_dmi::Float64
    n_incompatibilities::Float64
    h0::Float64
    h1::Float64
    h2::Float64
    s::Float64
    recombination_rate::Float64
    function DMIModel(;
            K::Real = 20.0,
            p_dmi::Real = 0.02,
            n_incompatibilities::Union{Nothing, Real} = nothing,
            h0::Real = 0.0,
            h1::Real = 0.5,
            h2::Real = 1.0,
            s::Real = 0.1,
            recombination_rate::Real = 0.5,
        )
        Kf = _check_nonnegative(K, :K)
        pf = _check_probability(p_dmi, :p_dmi)
        n_inc = if n_incompatibilities === nothing
            0.5 * pf * Kf * max(0.0, Kf - 1.0)
        else
            _check_nonnegative(n_incompatibilities, :n_incompatibilities)
        end
        h0f = _check_probability(h0, :h0)
        h1f = _check_probability(h1, :h1)
        h2f = _check_probability(h2, :h2)
        sf = _check_nonnegative(s, :s)
        cf = _check_positive(recombination_rate, :recombination_rate)
        cf <= 0.5 || throw(
            AdaptationDomainError(
                :recombination_rate, recombination_rate,
                "recombination rate must lie in (0, 0.5]",
            ),
        )
        return new(Kf, pf, n_inc, h0f, h1f, h2f, sf, cf)
    end
end

"""
    dmi_breakdown_score(model::DMIModel, gen::Symbol) -> NamedTuple

Compute the exact Turelli & Orr (2000) incompatible-genotype frequencies `(p0, p1, p2)` and
polygenic hybrid breakdown score ``S = n_{\\text{DMI}} (p_0 h_0 + p_1 h_1 + p_2 h_2)`` for
generation `gen ∈ (:P1, :P2, :F1, :F2, :BC1, :BC2)`.
"""
function dmi_breakdown_score(model::DMIModel, gen::Symbol)
    c = model.recombination_rate
    p0, p1, p2 = if gen === :P1 || gen === :P2
        (0.0, 0.0, 0.0)
    elseif gen === :F1
        (1.0, 0.0, 0.0)
    elseif gen === :F2
        (0.5 * ((1.0 - c)^2 + c^2), c * (1.0 - c), 0.25 * c^2)
    elseif gen === :BC1 || gen === :BC2
        (0.5 * (1.0 - c), 0.5 * c, 0.0)
    else
        throw(
            AdaptationDomainError(
                :gen, gen,
                "gen must be one of :P1, :P2, :F1, :F2, :BC1, :BC2",
            ),
        )
    end
    unit_score = p0 * model.h0 + p1 * model.h1 + p2 * model.h2
    total_score = model.n_incompatibilities * unit_score
    return (; p0, p1, p2, unit_score, total_score)
end

"""
    dmi_generation_fitness(model::DMIModel, gen::Symbol; exact_two_locus = false) -> Float64

Compute relative hybrid viability fitness for generation `gen ∈ (:P1, :P2, :F1, :F2, :BC1, :BC2)`
under `model`:

- Default (`exact_two_locus = false`): polygenic Turelli–Orr (2000) multiplicative fitness
  ``w = \\exp(-s \\cdot S_{\\text{gen}})`` (exact in the weak-effect polygenic limit).
- `exact_two_locus = true`: exact expectation across independent two-locus DMI pairs
  ``\\bar{w} = [(1 - p_0 - p_1 - p_2) + p_0 e^{-s h_0} + p_1 e^{-s h_1} + p_2 e^{-s h_2}]^{n_{\\text{DMI}}}``.
"""
function dmi_generation_fitness(
        model::DMIModel, gen::Symbol; exact_two_locus::Bool = false,
    )::Float64
    sc = dmi_breakdown_score(model, gen)
    if !exact_two_locus
        return exp(-model.s * sc.total_score)
    end
    w0 = exp(-model.s * model.h0)
    w1 = exp(-model.s * model.h1)
    w2 = exp(-model.s * model.h2)
    p_compat = max(0.0, 1.0 - sc.p0 - sc.p1 - sc.p2)
    w_pair = p_compat + sc.p0 * w0 + sc.p1 * w1 + sc.p2 * w2
    return w_pair^model.n_incompatibilities
end

"""
    HybridBreakdownTrajectory

Multi-generation Dobzhansky–Muller incompatibility purging trajectory from
[`simulate_hybrid_breakdown`](@ref). Implements `Tables.jl` row and column interfaces.
"""
struct HybridBreakdownTrajectory
    model::DMIModel
    generations::Vector{Int}
    mean_fitness::Vector{Float64}
    pair_fitness::Vector{Float64}
    incompatible_load::Vector{Float64}
    freq_A::Vector{Float64}
    freq_B::Vector{Float64}
    gamete_ab::Vector{Float64}
    gamete_Ab::Vector{Float64}
    gamete_aB::Vector{Float64}
    gamete_AB::Vector{Float64}
    min_fitness::Float64
    min_fitness_generation::Int
    final_fitness::Float64
end

"""
    simulate_hybrid_breakdown(model::DMIModel; n_generations = 25,
                              initial_admixture = 0.5,
                              start = :F1) -> HybridBreakdownTrajectory

Simulate exact deterministic two-locus viability selection and recombination purging across
`n_generations` generations of a hybrid population carrying `model.n_incompatibilities`
independent Dobzhansky–Muller incompatibility pairs.

- `start = :F1` (default): starts at generation 1 with a 100% ``F_1`` double-heterozygote
  cohort (`Ab/aB`), followed by ``F_2``, ``F_3``, ... under random mating and natural
  selection purging incompatible recombinant haplotypes.
- `start = :admixed`: starts at generation 1 with a panmictic admixed gamete pool
  consisting of fraction `1 - initial_admixture` of parental `Ab` gametes and fraction
  `initial_admixture` of donor `aB` gametes (revealing asymmetric purging when
  `initial_admixture != 0.5`).
"""
function simulate_hybrid_breakdown(
        model::DMIModel;
        n_generations::Integer = 25,
        initial_admixture::Real = 0.5,
        start::Symbol = :F1,
    )::HybridBreakdownTrajectory
    T = Int(n_generations)
    T >= 1 || throw(AdaptationDomainError(:n_generations, n_generations, "must be >= 1"))
    m_adm = _check_probability(initial_admixture, :initial_admixture)
    start in (:F1, :admixed) ||
        throw(AdaptationDomainError(:start, start, "start must be :F1 or :admixed"))

    c = model.recombination_rate
    n_inc = model.n_incompatibilities
    w0 = exp(-model.s * model.h0)
    w1 = exp(-model.s * model.h1)
    w2 = exp(-model.s * model.h2)

    gens = collect(1:T)
    mean_w = Vector{Float64}(undef, T)
    pair_w = Vector{Float64}(undef, T)
    inc_load = Vector{Float64}(undef, T)
    fA = Vector{Float64}(undef, T)
    fB = Vector{Float64}(undef, T)
    g_ab = Vector{Float64}(undef, T)
    g_Ab = Vector{Float64}(undef, T)
    g_aB = Vector{Float64}(undef, T)
    g_AB = Vector{Float64}(undef, T)

    # Gamete ordering: 1=ab, 2=Ab, 3=aB, 4=AB
    # Fitness matrix W[i, j] for diploid formed by gamete i and gamete j:
    # A present iff i or j in (2, 4); B present iff i or j in (3, 4)
    # Count of A alleles in {0, 1, 2} and B alleles in {0, 1, 2}:
    nA = (0, 1, 0, 1)
    nB = (0, 0, 1, 1)
    W = ones(Float64, 4, 4)
    for i in 1:4, j in 1:4
        a_cnt = nA[i] + nA[j]
        b_cnt = nB[i] + nB[j]
        if a_cnt == 1 && b_cnt == 1
            W[i, j] = w0
        elseif (a_cnt == 2 && b_cnt == 1) || (a_cnt == 1 && b_cnt == 2)
            W[i, j] = w1
        elseif a_cnt == 2 && b_cnt == 2
            W[i, j] = w2
        end
    end

    # Initialise gamete frequencies for generation 1 (or handle F1 directly at t = 1)
    g = if start === :admixed
        Float64[0.0, 1.0 - m_adm, m_adm, 0.0]
    else
        # F1 cohort produces these gametes after t = 1; handled below
        Float64[0.5 * c, 0.5 * (1.0 - c), 0.5 * (1.0 - c), 0.5 * c]
    end

    t_start = 1
    if start === :F1
        # Generation 1 is 100% F1 (Ab/aB double heterozygote)
        pair_w[1] = w0
        mean_w[1] = w0^n_inc
        inc_load[1] = 1.0 - mean_w[1]
        fA[1] = 0.5
        fB[1] = 0.5
        g_ab[1] = 0.0
        g_Ab[1] = 0.5
        g_aB[1] = 0.5
        g_AB[1] = 0.0
        t_start = 2
    end

    for t in t_start:T
        # Diploid genotype matrix P_ij = g[i] * g[j]
        w_bar = 0.0
        for i in 1:4, j in 1:4
            w_bar += g[i] * g[j] * W[i, j]
        end
        pair_w[t] = w_bar
        mean_w[t] = w_bar^n_inc
        inc_load[t] = 1.0 - mean_w[t]
        fA[t] = g[2] + g[4]
        fB[t] = g[3] + g[4]
        g_ab[t] = g[1]
        g_Ab[t] = g[2]
        g_aB[t] = g[3]
        g_AB[t] = g[4]

        # Post-selection phased genotype frequencies P*[i, j] = g[i] * g[j] * W[i, j] / w_bar
        inv_w = 1.0 / w_bar
        P11 = g[1] * g[1] * W[1, 1] * inv_w
        P22 = g[2] * g[2] * W[2, 2] * inv_w
        P33 = g[3] * g[3] * W[3, 3] * inv_w
        P44 = g[4] * g[4] * W[4, 4] * inv_w
        P12 = 2.0 * g[1] * g[2] * W[1, 2] * inv_w
        P13 = 2.0 * g[1] * g[3] * W[1, 3] * inv_w
        P14 = 2.0 * g[1] * g[4] * W[1, 4] * inv_w  # coupling AaBb (AB/ab)
        P23 = 2.0 * g[2] * g[3] * W[2, 3] * inv_w  # repulsion AaBb (Ab/aB)
        P24 = 2.0 * g[2] * g[4] * W[2, 4] * inv_w
        P34 = 2.0 * g[3] * g[4] * W[3, 4] * inv_w

        # Next-generation gametes with recombination fraction c
        gn1 = P11 + 0.5 * (P12 + P13) + 0.5 * (1.0 - c) * P14 + 0.5 * c * P23
        gn2 = P22 + 0.5 * (P12 + P24) + 0.5 * (1.0 - c) * P23 + 0.5 * c * P14
        gn3 = P33 + 0.5 * (P13 + P34) + 0.5 * (1.0 - c) * P23 + 0.5 * c * P14
        gn4 = P44 + 0.5 * (P24 + P34) + 0.5 * (1.0 - c) * P14 + 0.5 * c * P23
        s_tot = gn1 + gn2 + gn3 + gn4
        g = Float64[gn1 / s_tot, gn2 / s_tot, gn3 / s_tot, gn4 / s_tot]
    end

    min_w, idx_min = findmin(mean_w)
    return HybridBreakdownTrajectory(
        model, gens, mean_w, pair_w, inc_load, fA, fB, g_ab, g_Ab, g_aB, g_AB,
        min_w, gens[idx_min], mean_w[end],
    )
end
