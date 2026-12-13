# Heritability Estimation, Animal-Model REML, and Phenotyping Value of Information
Simon Frost

- [Measuring Whether Assisted Adaptation Is Worth
  Attempting](#measuring-whether-assisted-adaptation-is-worth-attempting)
- [Comparing Parent–Offspring, Nested Half-Sib, and REML Animal-Model
  Estimators](#comparing-parentoffspring-nested-half-sib-and-reml-animal-model-estimators)
- [Statistical Power Across Phenotyping
  Designs](#statistical-power-across-phenotyping-designs)
- [Provenance Grading (`ModelProvenance.jl`) and Phenotyping VOI / ENBS
  (`DecisionAnalysis.jl`)](#provenance-grading-modelprovenancejl-and-phenotyping-voi--enbs-decisionanalysisjl)

## Measuring Whether Assisted Adaptation Is Worth Attempting

Every assisted-adaptation forecast depends critically on narrow-sense
heritability $h^2 = V_A / V_P$ (Falconer and Mackay 1996; Lynch and
Walsh 1998). Yet for many threatened conservation taxa—from upland UK
*Sphagnum* moss populations to isolated Arctic charr lineages—wild
heritability of drought or thermal tolerance is either transferred from
a congeneric proxy taxon or constitutes a genuine empirical knowledge
gap. Investing in a multi-family phenotyping trial resolves that
epistemic uncertainty, but trials are costly and slow.

`AssistedAdaptationDesign.jl` unifies the full empirical-to-decision
pipeline:

1.  **Estimating $h^2$** via parent–offspring regression
    (`:parent_offspring`), one-way and nested sire/dam half-sib ANOVA
    (`:half_sib`), and exact spectral Profile REML linear mixed animal
    models (`:animal_model`) over complex inbred
    `EffectivePopulationSize.PedigreeData` pedigrees (Patterson and
    Thompson 1971; Kang et al. 2008).
2.  **Designing statistical power** (`phenotyping_study_power`) with
    exact finite-sample $F$- and $t$-distribution power verified against
    Monte Carlo trials.
3.  **Provenance grading** (`ModelProvenance.jl`) distinguishing
    empirical focal estimates from proxy taxa and unmeasured knowledge
    gaps.
4.  **Value-of-Information (VOI) trial sizing** (`DecisionAnalysis.jl`)
    via `phenotyping_study` (`PhenotypingStudy <: AbstractStudyDesign`)
    and `phenotyping_enbs_curve`, finding the exact family count
    maximising Expected Net Benefit of Sampling (ENBS) (Menzies 2016).

## Comparing Parent–Offspring, Nested Half-Sib, and REML Animal-Model Estimators

We construct a realistic 3-generation, 220-individual inbred
conservation broodstock pedigree
(`EffectivePopulationSize.PedigreeData`), simulate a quantitative
thermal-tolerance phenotype with true $V_A = 0.54$, $V_E = 0.96$
($h^2_{\text{true}} = 0.36$) and an environmental tank-temperature
covariate $x$, and mask the 20 founders’ phenotypes to illustrate
unphenotyped-ancestor BLUP breeding-value recovery. We also run
companion parent–offspring and nested sire/dam half-sib trials at the
same true $h^2 = 0.36$.

``` julia
include("../_common.jl")
using AssistedAdaptationDesign
using DecisionAnalysis
using EffectivePopulationSize
using LinearAlgebra
using ModelProvenance
using Plots
using Random
using ResilienceCore
using Statistics

rng = Xoshiro(2026)
h2_true = 0.36

# 1. Multi-generation inbred pedigree (20 founders -> 80 F1 -> 120 F2)
ids = collect(1:220)
sires = zeros(Int, 220)
dams = zeros(Int, 220)
idx = 21
for m in 1:10
    for k in 0:1
        f = 11 + mod(m - 1 + k, 10)
        for _ in 1:4
            sires[idx] = m
            dams[idx] = f
            idx += 1
        end
    end
end
for i in 101:220
    sires[i] = rand(rng, 21:60)
    dams[i] = rand(rng, 61:100)
end
ped = PedigreeData(ids, sires, dams)
A = pedigree_relationship_matrix(ped)
L_A = cholesky(Symmetric(A + 1.0e-12 * I)).L

u_true = sqrt(0.54) .* (L_A * randn(rng, 220))
x_cov = randn(rng, 220)
X = hcat(ones(220), x_cov)
y_full = 22.0 .+ 0.75 .* x_cov .+ u_true .+ sqrt(0.96) .* randn(rng, 220)
y_obs = Vector{Union{Missing, Float64}}(y_full)
for i in 1:20
    y_obs[i] = missing # unphenotyped wild founders
end

est_am = estimate_heritability(ped, y_obs; X = X, method = :animal_model)

# 2. Companion midparent-offspring trial (120 families, 4 offspring averaged per family)
n_fam_po = 120
a_s = sqrt(h2_true) .* randn(rng, n_fam_po)
a_d = sqrt(h2_true) .* randn(rng, n_fam_po)
p_s = a_s .+ sqrt(1.0 - h2_true) .* randn(rng, n_fam_po)
p_d = a_d .+ sqrt(1.0 - h2_true) .* randn(rng, n_fam_po)
mp = 0.5 .* (p_s .+ p_d)
off_mat = [
    22.0 + 0.5 * (a_s[i] + a_d[i]) + sqrt(0.5 * h2_true) * randn(rng) +
        sqrt(1.0 - h2_true) * randn(rng)
    for i in 1:n_fam_po, _ in 1:4
]
off = vec(mean(off_mat; dims = 2))
est_po = estimate_heritability(mp, off; method = :parent_offspring)

# 3. Companion nested paternal half-sib / full-sib trial (35 sires x 3 dams x 8 offspring)
s_vec = Int[]
d_vec = Int[]
y_hs = Float64[]
for s in 1:35
    us = sqrt(0.25 * h2_true) * randn(rng)
    for d_i in 1:3
        did = (s - 1) * 3 + d_i
        ud = sqrt(0.25 * h2_true + 0.04) * randn(rng) # includes small dominance/maternal variance
        for _ in 1:8
            push!(s_vec, s)
            push!(d_vec, did)
            push!(y_hs, 22.0 + us + ud + sqrt(1.0 - 0.5 * h2_true - 0.04) * randn(rng))
        end
    end
end
est_hs = estimate_heritability(s_vec, y_hs; dam = d_vec, method = :half_sib)

ebv_cor = cor(est_am.breeding_values, u_true)
founder_cor = cor(est_am.breeding_values[1:20], u_true[1:20])

md_table(
    ["Estimator", "n_obs", "h^2 estimate", "SE", "95% CI", "V_A", "V_P"],
    [
        [
            "Midparent-offspring OLS", est_po.n_obs, est_po.h2, est_po.se,
            "[$(round(est_po.ci_lower; digits = 2)), $(round(est_po.ci_upper; digits = 2))]",
            est_po.va, est_po.vp,
        ],
        [
            "Nested half-sib ANOVA", est_hs.n_obs, est_hs.h2, est_hs.se,
            "[$(round(est_hs.ci_lower; digits = 2)), $(round(est_hs.ci_upper; digits = 2))]",
            est_hs.va, est_hs.vp,
        ],
        [
            "Animal-model REML (pedigree)", est_am.n_obs, est_am.h2, est_am.se,
            "[$(round(est_am.ci_lower; digits = 2)), $(round(est_am.ci_upper; digits = 2))]",
            est_am.va, est_am.vp,
        ],
    ],
)
```

| Estimator | n_obs | h^2 estimate | SE | 95% CI | V_A | V_P |
|:---|---:|---:|---:|---:|---:|---:|
| Midparent-offspring OLS | 120 | 0.335 | 0.072 | \[0.19, 0.48\] | 0.12 | 0.357 |
| Nested half-sib ANOVA | 840 | 0.237 | 0.13 | \[-0.02, 0.49\] | 0.226 | 0.951 |
| Animal-model REML (pedigree) | 200 | 0.436 | 0.134 | \[0.17, 0.7\] | 0.683 | 1.566 |

All three estimators cover the true narrow-sense heritability $h^2 =$
0.36 within their 95% confidence intervals—midparent–offspring OLS
yields $\hat{h}^2 =$ 0.335 (95% CI \[0.19, 0.48\]), nested half-sib
ANOVA yields $\hat{h}^2 =$ 0.237 (95% CI \[-0.02, 0.49\]), and
animal-model REML yields $\hat{h}^2 =$ 0.436 (95% CI \[0.17,
0.7\])—while the animal-model REML achieves a BLUP breeding-value
accuracy of $r =$ 0.73 across all 220 individuals, including $r =$ 0.827
for the 20 unphenotyped wild founders inferred purely from descendant
phenotypes via $\mathbf{A} = 2\mathbf{K}$.

## Statistical Power Across Phenotyping Designs

Before conducting a trial in a new conservation species,
`phenotyping_study_power` quantifies exact finite-sample $F$- and
$t$-test detection power across family counts and mating designs:

``` julia
fam_grid = collect(10:5:60)
pwr_hs_10 = [phenotyping_study_power(0.30, S, 10; design = :half_sib).power for S in fam_grid]
pwr_hs_20 = [phenotyping_study_power(0.30, S, 20; design = :half_sib).power for S in fam_grid]
pwr_po_4 = [phenotyping_study_power(0.30, S, 4; design = :parent_offspring).power for S in fam_grid]

p1 = scatter(
    u_true[21:220], est_am.breeding_values[21:220];
    label = "Phenotyped descendants", color = :steelblue, alpha = 0.65, ms = 3.5,
    xlabel = "True breeding value (u)", ylabel = "REML BLUP estimate (u_hat)",
    title = "(A) Animal-Model BLUP Recovery (r = $(round(ebv_cor; digits = 2)))",
    legend = :topleft,
)
scatter!(
    p1, u_true[1:20], est_am.breeding_values[1:20];
    label = "Unphenotyped founders", color = :firebrick, ms = 5.5, markershape = :diamond,
)

p2 = plot(
    fam_grid, pwr_hs_10;
    label = "Half-sib (n = 10/sire)", color = :steelblue, lw = 2.5,
    xlabel = "Number of families / sires (S)", ylabel = "Exact detection power (alpha = 0.05)",
    title = "(B) Phenotyping Power for True h^2 = 0.30", ylims = (0, 1.03), legend = :bottomright,
)
plot!(p2, fam_grid, pwr_hs_20; label = "Half-sib (n = 20/sire)", color = :navy, lw = 2.5)
plot!(p2, fam_grid, pwr_po_4; label = "Midparent-offspring (n = 4)", color = :teal, ls = :dash, lw = 2.5)
hline!(p2, [0.80]; label = "80% power target", color = :firebrick, ls = :dot, lw = 1.6)

fig1 = plot(p1, p2; layout = (1, 2), size = (1040, 380), margin = 5Plots.mm)
png_figure(fig1)
```

![](03_heritability_estimation_and_phenotyping_voi_files/figure-commonmark/cell-3-output-1.png)

## Provenance Grading (`ModelProvenance.jl`) and Phenotyping VOI / ENBS (`DecisionAnalysis.jl`)

Statistical power alone does not tell a conservation funder whether a
phenotyping trial is *worth its cost*—only decision-theoretic Expected
Net Benefit of Sampling (ENBS) does. First, we convert our empirical
animal-model estimate and an unmeasured *Sphagnum* drought-heritability
prior into auditable `ModelProvenance.LiteratureParameter` records via
`heritability_to_literature_parameter`. Second, we construct a
sample-based `DecisionAnalysis.DecisionProblem` comparing
`:local_restoration` (safe baseline utility `0.50`) against
`:selective_breeding` (whose utility scales with true heritability as
`-0.18 + 2.1 * h2`, outperforming local restoration whenever
$h^2 > 0.324$). Using `phenotyping_enbs_curve`, we sweep half-sib family
counts $S \in \{5, 10, 15, 20, 30, 45, 65\}$ with exact scale-invariant
$F$-ratio importance-sampling EVSI (Menzies 2016) to identify the
optimal trial size!

``` julia
lp_emp = heritability_to_literature_parameter(
    est_am, :charr_ctmax_h2;
    label = "Arctic charr upper thermal limit heritability",
    grade = :empirical,
    citation_keys = ["Patterson1971", "Kang2008"],
    source_system = "Simulated Windermere Salvelinus alpinus pedigree",
)
lp_gap = heritability_to_literature_parameter(
    :sphagnum_drought_h2, 0.28, 0.02, 0.62;
    label = "UK upland Sphagnum drought-tolerance heritability",
    grade = :knowledge_gap,
    source_system = "UK blanket-bog Sphagnum papillosum",
)

# Decision problem over uncertain h2 ~ Uniform(0.02, 0.65)
rng_voi = Xoshiro(99)
n_draws = 1000
h2_prior = 0.02 .+ 0.63 .* rand(rng_voi, n_draws)
belief = SampleBelief((; h2 = h2_prior))
Q = Matrix{Float64}(undef, 2, n_draws)
for j in 1:n_draws
    Q[1, j] = 0.50
    Q[2, j] = -0.18 + 2.10 * h2_prior[j]
end
payoff = PayoffTable(
    Q;
    actions = [:local_restoration, :selective_breeding],
    states = state_labels(belief),
)
dp = DecisionProblem(payoff, belief)

fam_sweep = [5, 10, 15, 20, 30, 45, 65]
voi_res = phenotyping_enbs_curve(
    dp, :h2;
    family_counts = fam_sweep,
    offspring_per_family = 12,
    design = :half_sib,
    setup_cost = 0.012,
    per_family_cost = 0.0012,
    seed = 77,
    datasets = 800,
)

md_table(
    ["Sires (S)", "Total N", "EVSI", "Trial cost", "ENBS", "EVSI / EVPI"],
    [
        [
            row.n,
            row.n * 12,
            row.evsi,
            row.cost,
            row.enbs,
            row.evsi / Float64(voi_res.evpi),
        ] for row in voi_res.curve
    ],
)
```

| Sires (S) | Total N |  EVSI | Trial cost |  ENBS | EVSI / EVPI |
|:----------|--------:|------:|-----------:|------:|------------:|
| 5.0       |    60.0 | 0.036 |      0.018 | 0.018 |       0.255 |
| 10.0      |   120.0 | 0.058 |      0.024 | 0.034 |       0.404 |
| 15.0      |   180.0 | 0.087 |       0.03 | 0.057 |       0.613 |
| 20.0      |   240.0 | 0.099 |      0.036 | 0.063 |       0.695 |
| 30.0      |   360.0 |   0.1 |      0.048 | 0.052 |       0.704 |
| 45.0      |   540.0 | 0.115 |      0.066 | 0.049 |       0.805 |
| 65.0      |   780.0 | 0.119 |       0.09 | 0.029 |       0.838 |

``` julia
evsis = [row.evsi for row in voi_res.curve]
costs = [row.cost for row in voi_res.curve]
enbss = [row.enbs for row in voi_res.curve]
evpi_val = Float64(voi_res.evpi)

p3 = plot(
    fam_sweep, evsis;
    label = "EVSI (half-sib, n=12)", color = :steelblue, lw = 2.5, marker = :circle, ms = 4,
    xlabel = "Number of phenotyped sires (S)", ylabel = "Expected value / cost (utility units)",
    title = "(A) Value of Sample Information vs. Cost", legend = :bottomright,
)
plot!(p3, fam_sweep, costs; label = "Trial cost", color = :firebrick, ls = :dash, lw = 2.0)
hline!(p3, [evpi_val]; label = "EVPI ceiling ($(round(evpi_val; digits = 3)))", color = :navy, ls = :dot, lw = 1.8)

p4 = plot(
    fam_sweep, enbss;
    label = "ENBS = EVSI - Cost", color = :teal, lw = 2.8, marker = :diamond, ms = 4.5,
    xlabel = "Number of phenotyped sires (S)", ylabel = "Expected Net Benefit of Sampling",
    title = "(B) Optimal Phenotyping Trial Size (S* = $(voi_res.optimal.n))", legend = :topright,
)
hline!(p4, [0.0]; label = "Break-even", color = :gray45, ls = :dot)
vline!(p4, [voi_res.optimal.n]; label = "Optimal S* = $(voi_res.optimal.n)", color = :darkorange, ls = :dash, lw = 2.0)

fig2 = plot(p3, p4; layout = (1, 2), size = (1040, 380), margin = 5Plots.mm)
png_figure(fig2)
```

![](03_heritability_estimation_and_phenotyping_voi_files/figure-commonmark/cell-5-output-1.png)

Finally, we log the empirical heritability estimation event in a
`ResilienceCore.ModelLedger`:

``` julia
audit_event = breeding_derivation_event(est_am; target = :charr_ctmax_heritability)
println("Provenance record (empirical): ", lp_emp)
println("Provenance record (gap):       ", lp_gap)
println("ResilienceCore audit event:    ", audit_event)
```

    Provenance record (empirical): LiteratureParameter(:charr_ctmax_h2, 0.4362957036853125 [0.17294540081237386, 0.6996460065582512] "dimensionless", grade=:empirical, axis=:epistemic)
    Provenance record (gap):       LiteratureParameter(:sphagnum_drought_h2, 0.28 [0.02, 0.62] "dimensionless", grade=:knowledge_gap, axis=:epistemic)
    ResilienceCore audit event:    DerivationEvent(:parameterize, :charr_ctmax_heritability, verification=:checked_runtime, note="Estimated narrow-sense heritability via :animal_model (h^2=0.436 +/- 0.134, n=200).")

Whereas traditional 80% statistical power recommends roughly 35–45
half-sib families to confirm $h^2 = 0.30$ significantly above zero, the
decision-theoretic ENBS curve peaks at $S^* =$ 20 families: beyond that
point, diminishing marginal decision improvement is outweighed by
marginal phenotyping costs.

```@raw html
<div id="refs" class="references csl-bib-body hanging-indent">
```

```@raw html
<div id="ref-Falconer1996" class="csl-entry">
```

Falconer, D. S., and Trudy F. C. Mackay. 1996. *Introduction to
Quantitative Genetics*. 4th ed. Longman.

```@raw html
</div>
```

```@raw html
<div id="ref-Kang2008" class="csl-entry">
```

Kang, Hyun Min, Noah A. Zaitlen, Claire M. Wade, et al. 2008. “Efficient
Control of Population Structure in Model Organism Association Mapping.”
*Genetics* 178 (3): 1709–23.
<https://doi.org/10.1534/genetics.107.080101>.

```@raw html
</div>
```

```@raw html
<div id="ref-Lynch1998" class="csl-entry">
```

Lynch, Michael, and Bruce Walsh. 1998. *Genetics and Analysis of
Quantitative Traits*. Sinauer Associates.

```@raw html
</div>
```

```@raw html
<div id="ref-Menzies2016" class="csl-entry">
```

Menzies, Nicolas A. 2016. “An Efficient Estimator for the Expected Value
of Sample Information.” *Medical Decision Making* 36 (3): 308–20.
<https://doi.org/10.1177/0272989X15583495>.

```@raw html
</div>
```

```@raw html
<div id="ref-Patterson1971" class="csl-entry">
```

Patterson, H. D., and R. Thompson. 1971. “Recovery of Inter-Block
Information When Block Sizes Are Unequal.” *Biometrika* 58 (3): 545–54.
<https://doi.org/10.1093/biomet/58.3.545>.

```@raw html
</div>
```

```@raw html
</div>
```
