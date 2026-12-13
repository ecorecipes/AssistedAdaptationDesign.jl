# Outbreeding Depression, Assisted Gene Flow Windows, and Ryman-Laikre Wild Refuges
Simon Frost

- [Balancing Evolutionary Rescue Against Outbreeding and Genetic
  Dilution](#balancing-evolutionary-rescue-against-outbreeding-and-genetic-dilution)
- [Deceptive $F_1$ Heterosis Versus $F_2$ Breakdown: Lynch (1991) and
  DMI
  Purging](#deceptive-f_1-heterosis-versus-f_2-breakdown-lynch-1991-and-dmi-purging)
- [Safe Assisted Gene Flow Migration Window
  $[m_{\min}, m_{\max}]$](#safe-assisted-gene-flow-migration-window-m_min-m_max)
- [Joint Ryman–Laikre Supportive Stocking and Split-Population Wild
  Refuge
  Optimisation](#joint-rymanlaikre-supportive-stocking-and-split-population-wild-refuge-optimisation)
- [Stochastic Genetic-Rescue PVA Bridge
  (`PopulationViability.jl`)](#stochastic-genetic-rescue-pva-bridge-populationviabilityjl)

## Balancing Evolutionary Rescue Against Outbreeding and Genetic Dilution

Assisted Gene Flow (AGF) and supportive captive breeding aim to
accelerate climate adaptation by introducing pre-adapted alleles from
warmer donor populations or selected broodstocks (Aitken and Whitlock
2013). Yet conservation managers face three coupled genetic risks that
can turn a well-intentioned translocation into a net fitness loss:

1.  **Delayed $F_2$/backcross hybrid breakdown** (Lynch 1991; Orr 1995;
    Turelli and Orr 2000): $F_1$ hybrids frequently display deceptive
    heterosis while hiding recessive Dobzhansky–Muller incompatibilities
    (DMIs) and coadapted epistatic gene complexes that break apart after
    recombination in $F_2$, backcross, and $F_3$ generations.
2.  **Local-adaptation swamping** (Bürger and Lynch 1995; Aitken and
    Whitlock 2013): insufficient migration fails to track climate
    velocity $v_{\text{climate}}$, whereas excessive migration
    overshoots the current local optimum and inflates standing variance
    load.
3.  **Ryman–Laikre effective-size dilution** (Ryman and Laikre 1991):
    flooding a large wild population with offspring from a small captive
    broodstock ($N_{e,c} \ll N_{e,w}$) collapses total $N_e$ unless
    bounded by a controlled stocking fraction and unstocked wild split
    refuges.

This vignette demonstrates `AssistedAdaptationDesign.jl`’s complete
outbreeding, AGF, Ryman–Laikre refuge, and `PopulationViability.jl`
coupling pipeline.

## Deceptive $F_1$ Heterosis Versus $F_2$ Breakdown: Lynch (1991) and DMI Purging

We first specify a six-parameter `LynchEpistasisModel` featuring
dominance heterosis ($d = 0.40$, $dd = 0.10$) alongside strong parental
coadaptation ($aa = 0.34$), and verify that weighted least-squares
joint-scaling (`fit_lynch_epistasis`) cleanly rejects the 3-parameter
additive–dominance null model (Lynch 1991). Next we evaluate a polygenic
`DMIModel` ($K = 22$ divergent substitutions, $p_{\text{DMI}} = 0.04$,
recessive $h_0 = 0.0, h_1 = 0.45, h_2 = 1.0$, $s = 0.14$) (Orr 1995;
Turelli and Orr 2000) and simulate 30 generations of deterministic
two-locus purging starting from both a 100% $F_1$ swarm and an
asymmetric 20% donor admixture pulse.

``` julia
include("../_common.jl")
using AssistedAdaptationDesign
using EffectivePopulationSize
using Plots
using PopulationViability
using Random

lynch = LynchEpistasisModel(1.0, 0.18, 0.40, 0.34, 0.04, 0.10)
gens_lc = [:P1, :P2, :F1, :F2, :BC1, :BC2, :F3]
means_lc = Float64[hybrid_generation_mean(lynch, g) for g in gens_lc]
midp = 0.5 * (means_lc[1] + means_lc[2])

fit_null = fit_lynch_epistasis(gens_lc, means_lc, fill(0.015, length(gens_lc)); epistasis = false)
fit_full = fit_lynch_epistasis(gens_lc, means_lc, fill(0.015, length(gens_lc)); epistasis = true)

dmi = DMIModel(; K = 22.0, p_dmi = 0.04, h0 = 0.0, h1 = 0.45, h2 = 1.0, s = 0.14)
tr_f1 = simulate_hybrid_breakdown(dmi; n_generations = 30, start = :F1)
tr_adm20 = simulate_hybrid_breakdown(dmi; n_generations = 30, initial_admixture = 0.20, start = :admixed)

md_table(
    ["Generation", "Lynch mean", "Delta vs midparent", "DMI score S", "DMI fitness w"],
    [
        [
            g,
            hybrid_generation_mean(lynch, g),
            hybrid_generation_mean(lynch, g) - midp,
            g === :F3 ? NaN : dmi_breakdown_score(dmi, g).total_score,
            g === :F3 ? NaN : dmi_generation_fitness(dmi, g; exact_two_locus = true),
        ] for g in gens_lc
    ],
)
```

| Generation | Lynch mean | Delta vs midparent | DMI score S | DMI fitness w |
|:-----------|-----------:|-------------------:|------------:|--------------:|
| `P1`       |       1.52 |               0.18 |         0.0 |           1.0 |
| `P2`       |       1.16 |              -0.18 |         0.0 |           1.0 |
| `F1`       |        1.5 |               0.16 |         0.0 |           1.0 |
| `F2`       |      1.225 |             -0.115 |       1.617 |         0.803 |
| `BC1`      |       1.41 |               0.07 |        1.04 |         0.868 |
| `BC2`      |       1.21 |              -0.13 |        1.04 |         0.868 |
| `F3`       |      1.106 |             -0.234 |         NaN |           NaN |

Look closely at the contrast between $F_1$ and $F_2$: under Lynch
(1991), $F_1$ exceeds the midparent by +0.16 (heterosis) while $F_2$
falls below the midparent by 0.115, and the additive–dominance null
model is decisively rejected ($\chi^2 =$ 309.0, $\text{df} =$ 4). Under
recessive DMIs ($h_0 = 0$), $F_1$ suffers zero fitness loss ($w = 1.0$),
concealing an immediate drop to 0.803 in $F_2$ that takes dozens of
generations to purge under symmetric admixture—whereas a 20% donor pulse
purges minority incompatibilities much faster.

``` julia
p1 = bar(
    1:length(gens_lc), means_lc;
    xticks = (1:length(gens_lc), String.(gens_lc)),
    ylabel = "Expected fitness / trait mean",
    title = "(A) Lynch (1991) Line-Cross Trajectory",
    color = [:gray55, :gray55, :teal, :firebrick, :darkorange, :darkorange, :maroon],
    linecolor = :black, lw = 0.6, legend = false, ylims = (0.9, 1.6),
)
hline!(p1, [midp]; color = :black, ls = :dash, lw = 1.5)
annotate!(p1, 3, means_lc[3] + 0.045, text("F1 heterosis", 8, :center))
annotate!(p1, 4, means_lc[4] + 0.045, text("F2 breakdown", 8, :center))

p2 = plot(
    tr_f1.generations, tr_f1.mean_fitness;
    label = "F1 swarm (50/50)", color = :firebrick, lw = 2.5,
    xlabel = "Generation", ylabel = "Relative hybrid viability fitness",
    title = "(B) DMI Hybrid Breakdown & Purging", ylims = (0.55, 1.03), legend = :bottomright,
)
plot!(p2, tr_adm20.generations, tr_adm20.mean_fitness; label = "20% donor admixture", color = :steelblue, lw = 2.5)
hline!(p2, [1.0]; label = "Parental baseline", color = :gray45, ls = :dot)

fig1 = plot(p1, p2; layout = (1, 2), size = (1040, 380), margin = 5Plots.mm)
png_figure(fig1)
```

![](02_outbreeding_depression_and_agf_refuges_files/figure-commonmark/cell-3-output-1.png)

## Safe Assisted Gene Flow Migration Window $[m_{\min}, m_{\max}]$

We next parameterise a coupled migration–selection–drift
`AssistedGeneFlowModel` facing climate velocity
$v_{\text{climate}} = 0.16$ SD/generation with a warm-preadapted donor
($\Delta\theta = +2.0$ SD ahead of the current optimum), and compute the
exact quasi-stationary safe migration window `[m_min, m_max]` both
without and with an outbreeding penalty ($\delta_{\text{out}} = 0.18$).

``` julia
agf_base = AssistedGeneFlowModel(;
    r_max = 0.35, carrying_capacity = 800.0, omega2 = 6.0,
    V_A0 = 0.25, V_E = 0.75, V_M = 0.002,
    v_climate = 0.16, donor_mismatch = 2.0, migration_rate = 0.0,
    N0 = 300.0, outbreeding_penalty = 0.0, n_generations = 70,
)
agf_dmi = AssistedGeneFlowModel(;
    r_max = 0.35, carrying_capacity = 800.0, omega2 = 6.0,
    V_A0 = 0.25, V_E = 0.75, V_M = 0.002,
    v_climate = 0.16, donor_mismatch = 2.0, migration_rate = 0.0,
    N0 = 300.0, outbreeding_penalty = 0.18, n_generations = 70,
)

b_clean = critical_migration_bounds(agf_base)
b_dmi = critical_migration_bounds(agf_dmi)

tr_no_agf = simulate_agf(agf_base)
tr_opt_agf = simulate_agf(AssistedGeneFlowModel(;
    r_max = 0.35, carrying_capacity = 800.0, omega2 = 6.0,
    V_A0 = 0.25, V_E = 0.75, V_M = 0.002,
    v_climate = 0.16, donor_mismatch = 2.0, migration_rate = b_clean.m_opt,
    N0 = 300.0, n_generations = 70,
))
tr_swamp_agf = simulate_agf(AssistedGeneFlowModel(;
    r_max = 0.35, carrying_capacity = 800.0, omega2 = 6.0,
    V_A0 = 0.25, V_E = 0.75, V_M = 0.002,
    v_climate = 0.16, donor_mismatch = 2.0, migration_rate = 0.85,
    N0 = 300.0, n_generations = 70,
))

md_table(
    ["Scenario", "m_min", "m_opt", "m_max", "r*(0)", "r*(m_opt)"],
    [
        ["No outbreeding penalty", b_clean.m_min, b_clean.m_opt, b_clean.m_max, b_clean.no_agf_growth_rate, b_clean.max_growth_rate],
        ["With outbreeding penalty (0.18)", b_dmi.m_min, b_dmi.m_opt, b_dmi.m_max, b_dmi.no_agf_growth_rate, b_dmi.max_growth_rate],
    ],
)
```

| Scenario                        | m_min | m_opt | m_max | r\*(0) | r\*(m_opt) |
|:--------------------------------|------:|------:|------:|-------:|-----------:|
| No outbreeding penalty          | 0.011 | 0.074 | 0.833 | -1.161 |      0.251 |
| With outbreeding penalty (0.18) | 0.011 | 0.065 | 0.376 | -1.161 |      0.227 |

Without assisted gene flow ($m = 0$), the recipient population cannot
track the shifting optimum and declines steeply ($r^*(0) =$ -1.161). A
modest influx of pre-adapted donors ($m \ge m_{\min} =$ 0.011) restores
positive quasi-stationary growth, peaking at $m_{\text{opt}} =$ 0.074
($r^* =$ 0.251), while migration above $m_{\max} =$ 0.833 swamps local
adaptation (illustrated by the `m = 0.85` curve in Panel A below).
Imposing an outbreeding penalty ($\delta_{\text{out}} = 0.18$) leaves
the minimum rescue threshold almost unchanged ($m_{\min} =$ 0.011) but
shrinks the upper safe migration bound by more than half (to
$m_{\max} =$ 0.376) and lowers peak growth to $r^* =$ 0.227 at
$m_{\text{opt}} =$ 0.065.

## Joint Ryman–Laikre Supportive Stocking and Split-Population Wild Refuge Optimisation

When a captive broodstock has effective size $N_{e,c} = 25$
supplementing a wild population of $N_{e,w} = 400$, unrestricted
stocking collapses total effective size via the Ryman–Laikre effect
(Ryman and Laikre 1991). Using `optimal_broodstock_split`, we jointly
optimise the stocked-zone captive fraction $x$ and unstocked wild refuge
fraction $r_{\text{refuge}}$ subject to maintaining
$N_{e,\text{combined}} / N_{e,w} \ge 0.60$, where expected long-term
persistence combines adaptive gain in the managed compartment and wild
evolutionary insurance in the unstocked refuge.

``` julia
ne_w = 400.0
ne_c = 25.0
persistence_obj(x, r) = (1.0 - r) * (0.40 + 0.50 * (1.0 - exp(-6.0 * x))) + 0.55 * r + 0.18 * sqrt(r * (1.0 - r))

split_res = optimal_broodstock_split(
    ne_w, ne_c, persistence_obj;
    min_ne_ratio = 0.60,
    refuge_fractions = 0.0:0.05:0.8,
    stocking_grid = 0.0:0.02:1.0,
)

# Extract Pareto profile of best feasible objective vs refuge fraction r
r_unique = sort(unique(row.refuge_fraction for row in split_res.grid))
best_obj_by_r = Float64[]
best_x_by_r = Float64[]
for r in r_unique
    sub = [row for row in split_res.grid if row.refuge_fraction == r && row.feasible]
    if isempty(sub)
        push!(best_obj_by_r, NaN)
        push!(best_x_by_r, NaN)
    else
        _, bi = findmax(row.adaptive_gain for row in sub)
        push!(best_obj_by_r, sub[bi].adaptive_gain)
        push!(best_x_by_r, sub[bi].stocking_fraction)
    end
end

p3 = plot(
    tr_no_agf.generations, tr_no_agf.abundance;
    label = "No AGF (m = 0)", color = :firebrick, lw = 2.5,
    xlabel = "Generation", ylabel = "Population abundance (N_t)",
    title = "(A) Assisted Gene Flow Rescue vs. Swamping", legend = :right,
)
plot!(p3, tr_opt_agf.generations, tr_opt_agf.abundance; label = "Optimal AGF (m = $(round(b_clean.m_opt; digits = 2)))", color = :teal, lw = 2.5)
plot!(p3, tr_swamp_agf.generations, tr_swamp_agf.abundance; label = "Swamped AGF (m = 0.85)", color = :darkorange, ls = :dash, lw = 2.2)

p4 = plot(
    r_unique, best_obj_by_r;
    label = "Max feasible persistence", color = :navy, lw = 2.5, marker = :circle, ms = 3.5,
    xlabel = "Unstocked wild refuge fraction (r_refuge)",
    ylabel = "Expected persistence objective",
    title = "(B) Ryman-Laikre Refuge Allocation (Ne >= 60% wild)", legend = :bottomright,
)
vline!(p4, [split_res.optimal_refuge_fraction]; label = "Optimal r* = $(round(split_res.optimal_refuge_fraction; digits = 2))", color = :teal, ls = :dash, lw = 2.0)

fig2 = plot(p3, p4; layout = (1, 2), size = (1040, 380), margin = 5Plots.mm)
png_figure(fig2)
```

![](02_outbreeding_depression_and_agf_refuges_files/figure-commonmark/cell-5-output-1.png)

## Stochastic Genetic-Rescue PVA Bridge (`PopulationViability.jl`)

Finally, loading `PopulationViability` activates
`AssistedAdaptationDesignPopulationViabilityExt`.
`agf_to_genetic_rescue_spec` translates our `AssistedGeneFlowModel` and
`DMIModel` directly into a `PopulationViability.GeneticRescueSpec`
carrying the DMI-derived $F_2$ outbreeding penalty, and evaluates paired
Common Random Numbers rescue trajectories using the haploid
lethal-equivalents rate $B = (2B)/2 =$ 3.145 per gamete (from O’Grady et
al. 2006’s median diploid $2B = 6.29$):

``` julia
U_pva = [0.38 0.0; 0.30 0.74]
F_pva = [0.0 1.45; 0.0 0.0]
demog = StochasticPVAModel(U_pva, F_pva; carrying_capacity = 350.0, env_sd_survival = 0.09)
b_haploid = haploid_lethal_equivalents(LETHAL_EQUIVALENTS_JUVENILE)

agf_pva = AssistedGeneFlowModel(;
    migration_rate = 0.10, ne_nc_ratio = 0.25, N0 = 100.0, n_generations = 30,
)
spec_clean = agf_to_genetic_rescue_spec(
    agf_pva, demog;
    n0 = [50.0, 50.0], n_reps = 150, frequency = 4, initial_inbreeding = 0.15,
    lethal_equivalents_survival = b_haploid,
)
spec_dmi = agf_to_genetic_rescue_spec(
    agf_pva, demog;
    n0 = [50.0, 50.0], dmi_model = dmi, n_reps = 150, frequency = 4, initial_inbreeding = 0.15,
    lethal_equivalents_survival = b_haploid,
)

sim_clean = simulate_genetic_rescue(spec_clean; rng = Xoshiro(42))
sim_dmi = simulate_genetic_rescue(spec_dmi; rng = Xoshiro(42))

md_table(
    ["PVA Genetic Rescue Spec", "Outbreeding penalty", "Baseline P(ext)", "Rescued P(ext)", "Inbreeding reduction"],
    [
        ["No DMI penalty", spec_clean.outbreeding_penalty, sim_clean.baseline_extinction_prob, sim_clean.rescued_extinction_prob, sim_clean.inbreeding_reduction],
        ["DMI-calibrated F2 penalty", spec_dmi.outbreeding_penalty, sim_dmi.baseline_extinction_prob, sim_dmi.rescued_extinction_prob, sim_dmi.inbreeding_reduction],
    ],
)
```

| PVA Genetic Rescue Spec | Outbreeding penalty | Baseline P(ext) | Rescued P(ext) | Inbreeding reduction |
|:---|---:|---:|---:|---:|
| No DMI penalty | 0.0 | 1.0 | 0.107 | 0.681 |
| DMI-calibrated F2 penalty | 0.197 | 1.0 | 0.227 | 0.67 |

Without genetic rescue, inbreeding depression from $F_0 = 0.15$ drives
the baseline extinction probability to 1.0 over the 30-generation
horizon. Periodic translocation (10 migrants every 4 generations)
reduces mean inbreeding by 0.681 and cuts extinction probability to
0.107 in the absence of outbreeding depression. Incorporating the
DMI-calibrated $F_2$ outbreeding penalty (0.197) roughly doubles
residual extinction risk to 0.227 (inbreeding reduction 0.67),
illustrating both the strong net viability gain of genetic rescue and
the measurable demographic cost of divergent-donor incompatibilities.

In the final tutorial ([Heritability Estimation, Animal-Model REML, and
Phenotyping Value of
Information](03_heritability_estimation_and_phenotyping_voi.md)),
we show how to estimate unknown narrow-sense heritability empirically
and decide how many phenotyping families are worth funding before
committing to a breeding programme.

```@raw html
<div id="refs" class="references csl-bib-body hanging-indent">
```

```@raw html
<div id="ref-Aitken2013" class="csl-entry">
```

Aitken, Sally N., and Michael C. Whitlock. 2013. “Assisted Gene Flow to
Facilitate Local Adaptation to Climate Change.” *Annual Review of
Ecology, Evolution, and Systematics* 44: 367–88.
<https://doi.org/10.1146/annurev-ecolsys-110512-135747>.

```@raw html
</div>
```

```@raw html
<div id="ref-Burger1995" class="csl-entry">
```

Bürger, Reinhard, and Michael Lynch. 1995. “Evolution and Extinction in
a Changing Environment: A Quantitative-Genetic Analysis.” *Evolution* 49
(1): 151–63. <https://doi.org/10.1111/j.1558-5646.1995.tb05967.x>.

```@raw html
</div>
```

```@raw html
<div id="ref-Lynch1991" class="csl-entry">
```

Lynch, Michael. 1991. “The Genetic Interpretation of Inbreeding
Depression and Outbreeding Depression.” *Evolution* 45 (3): 622–29.
<https://doi.org/10.1111/j.1558-5646.1991.tb04333.x>.

```@raw html
</div>
```

```@raw html
<div id="ref-Orr1995" class="csl-entry">
```

Orr, H. Allen. 1995. “The Population Genetics of Speciation: The
Evolution of Hybrid Incompatibilities.” *Genetics* 139 (4): 1805–13.
<https://doi.org/10.1093/genetics/139.4.1805>.

```@raw html
</div>
```

```@raw html
<div id="ref-Ryman1991" class="csl-entry">
```

Ryman, Nils, and Linda Laikre. 1991. “Effects of Supportive Breeding on
the Genetically Effective Population Size.” *Conservation Biology* 5
(3): 325–29. <https://doi.org/10.1111/j.1523-1739.1991.tb00144.x>.

```@raw html
</div>
```

```@raw html
<div id="ref-Turelli2000" class="csl-entry">
```

Turelli, Michael, and H. Allen Orr. 2000. “Dominance, Epistasis and the
Genetics of Postzygotic Isolation.” *Genetics* 154 (4): 1663–79.
<https://doi.org/10.1093/genetics/154.4.1663>.

```@raw html
</div>
```

```@raw html
</div>
```
