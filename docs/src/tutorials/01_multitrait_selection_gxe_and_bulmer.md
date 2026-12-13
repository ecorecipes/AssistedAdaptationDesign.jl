# Multi-Trait Selective Breeding Under Bulmer Variance Erosion, Pleiotropic Trade-Offs, and G x E Transfer
Simon Frost

- [Why Naive Single-Trait Breeder Projections Overstate Assisted
  Adaptation](#why-naive-single-trait-breeder-projections-overstate-assisted-adaptation)
- [Bulmer Variance Erosion Versus Naive and Finite-$N_e$
  Projections](#bulmer-variance-erosion-versus-naive-and-finite-n_e-projections)
- [Pleiotropic Trade-Offs: Smith–Hazel Versus Kempthorne–Nordskog
  Restricted
  Index](#pleiotropic-trade-offs-smithhazel-versus-kempthornenordskog-restricted-index)
- [Captive-to-Wild $G \times E$ Attenuation and Genomic Selection
  Transfer
  ($F_{ST}$)](#captive-to-wild-g-times-e-attenuation-and-genomic-selection-transfer-f_st)
- [Recording the Breeding Design in a
  `ResilienceCore.ModelLedger`](#recording-the-breeding-design-in-a-resiliencecoremodelledger)

## Why Naive Single-Trait Breeder Projections Overstate Assisted Adaptation

Assisted-adaptation breeding programmes—such as selecting coldwater
salmonids for elevated upper thermal tolerance (`CTmax`) or upland
*Sphagnum* moss clones for drought resilience—rarely obey the naive
constant-variance breeder’s equation $R_t = i h_0^2 \sigma_{P,0}$ across
multiple generations (Lande 1979; Falconer and Mackay 1996). Four
quantitative-genetic mechanisms routinely erode realised wild
adaptation:

1.  **Bulmer gametic-phase disequilibrium** (Bulmer 1971): truncation
    selection generates negative linkage disequilibrium among alleles of
    like sign, depressing standing additive variance $\mathbf{G}_t$ from
    generation 2 onward even in infinite populations.
2.  **Finite-$N_e$ genetic drift**: small captive broodstocks erode
    genic variance by $(1 - 1 / (2 N_e))$ per generation.
3.  **Antagonistic pleiotropy**: selecting aggressively on stress
    tolerance induces deleterious correlated responses in non-target
    fitness components such as fecundity or immune defence unless
    controlled by a restricted selection index (Smith 1936; Hazel 1943;
    Kempthorne and Nordskog 1959).
4.  **Captive-to-wild $G \times E$ and genomic-prediction decay**
    (Falconer 1952): imperfect genetic correlation $r_G < 1$ between
    hatchery/glasshouse assays and wild habitats, lower wild
    heritability $h^2_{\text{wild}} < h^2_{\text{lab}}$, and
    linkage-phase erosion across divergent populations ($F_{ST} > 0$)
    attenuate realised field gains.

In this vignette we model all four processes jointly in
`AssistedAdaptationDesign.jl`, cross-check exact Bulmer equilibrium
predictions, compare unconstrained Smith–Hazel against
Kempthorne–Nordskog restricted indices, and record the breeding design
as a `ResilienceCore.DerivationEvent`.

## Bulmer Variance Erosion Versus Naive and Finite-$N_e$ Projections

We start with a single stress-tolerance trait having initial additive
genetic variance $V_{A,0} = 0.40$ and phenotypic variance
$V_{P,0} = 1.00$ ($h_0^2 = 0.40$) under upper-tail truncation of the top
$p = 10\%$ of breeders each generation over 20 generations.

``` julia
include("../_common.jl")
using AssistedAdaptationDesign
using EffectivePopulationSize
using Plots
using ResilienceCore
using Tables

t10 = truncation_selection_intensity(0.10)
eq = bulmer_equilibrium_variance(0.40, 0.60, t10.variance_reduction)

G1 = reshape([0.40], 1, 1)
P1 = reshape([1.00], 1, 1)

prog_naive = SelectionProgramme(
    G1, P1;
    trait_names = [:thermal_ctmax],
    truncation_fraction = 0.10,
    n_generations = 20,
    ne = Inf,
    bulmer = false,
)
prog_bulmer = SelectionProgramme(
    G1, P1;
    trait_names = [:thermal_ctmax],
    truncation_fraction = 0.10,
    n_generations = 20,
    ne = Inf,
    bulmer = true,
)
prog_drift = SelectionProgramme(
    G1, P1;
    trait_names = [:thermal_ctmax],
    truncation_fraction = 0.10,
    n_generations = 20,
    ne = 30.0,
    bulmer = true,
)

tr_naive = simulate_selection_response(prog_naive)
tr_bulmer = simulate_selection_response(prog_bulmer)
tr_drift = simulate_selection_response(prog_drift)

md_table(
    ["Regime", "Gen 1 R", "Gen 20 R", "Cumulative gain", "Final V_A", "Final h^2"],
    [
        [
            "Naive constant G (Ne = Inf)",
            tr_naive.response[1, 1],
            tr_naive.response[end, 1],
            tr_naive.mean_phenotype[end, 1],
            tr_naive.G_series[end][1, 1],
            tr_naive.heritability[end, 1],
        ],
        [
            "Bulmer erosion (Ne = Inf)",
            tr_bulmer.response[1, 1],
            tr_bulmer.response[end, 1],
            tr_bulmer.mean_phenotype[end, 1],
            tr_bulmer.G_series[end][1, 1],
            tr_bulmer.heritability[end, 1],
        ],
        [
            "Bulmer + drift (Ne = 30)",
            tr_drift.response[1, 1],
            tr_drift.response[end, 1],
            tr_drift.mean_phenotype[end, 1],
            tr_drift.G_series[end][1, 1],
            tr_drift.heritability[end, 1],
        ],
    ],
)
```

| Regime | Gen 1 R | Gen 20 R | Cumulative gain | Final V_A | Final h^2 |
|:---|---:|---:|---:|---:|---:|
| Naive constant G (Ne = Inf) | 0.702 | 0.702 | 14.04 | 0.4 | 0.4 |
| Bulmer erosion (Ne = Inf) | 0.702 | 0.573 | 11.627 | 0.312 | 0.342 |
| Bulmer + drift (Ne = 30) | 0.702 | 0.451 | 10.362 | 0.231 | 0.278 |

Notice that after 20 generations under infinite $N_e$, the simulated
additive variance converges to 0.31154 matching the exact closed-form
Bulmer (1971) equilibrium 0.31154 ($h^2_{\text{eq}} =$ 0.3418). Adding
finite-broodstock drift ($N_e = 30$) compounds Bulmer erosion and cuts
cumulative 20-generation gain by 26.2% relative to the naive projection
(from 14.04 down to 10.36 SD units).

``` julia
gens = tr_bulmer.generations
va_naive = [G[1, 1] for G in tr_naive.G_series]
va_bulmer = [G[1, 1] for G in tr_bulmer.G_series]
va_drift = [G[1, 1] for G in tr_drift.G_series]

p1 = plot(
    gens, va_naive;
    label = "Naive (no Bulmer)", color = :gray45, ls = :dash,
    xlabel = "Generation", ylabel = "Additive genetic variance (V_A)",
    title = "(A) Additive Variance Erosion", ylims = (0, 0.46), legend = :topright,
)
plot!(p1, gens, va_bulmer; label = "Bulmer (Ne = Inf)", color = :steelblue, lw = 2.5)
hline!(p1, [eq.va_eq]; label = "Exact Bulmer eq.", color = :navy, ls = :dot, lw = 1.6)
plot!(p1, gens, va_drift; label = "Bulmer + drift (Ne = 30)", color = :firebrick, lw = 2.5)

p2 = plot(
    gens, vec(tr_naive.mean_phenotype);
    label = "Naive (no Bulmer)", color = :gray45, ls = :dash,
    xlabel = "Generation", ylabel = "Cumulative genetic gain (SD units)",
    title = "(B) Cumulative Selection Response", legend = :topleft,
)
plot!(p2, gens, vec(tr_bulmer.mean_phenotype); label = "Bulmer (Ne = Inf)", color = :steelblue, lw = 2.5)
plot!(p2, gens, vec(tr_drift.mean_phenotype); label = "Bulmer + drift (Ne = 30)", color = :firebrick, lw = 2.5)

fig1 = plot(p1, p2; layout = (1, 2), size = (1020, 380), margin = 5Plots.mm)
png_figure(fig1)
```

![](01_multitrait_selection_gxe_and_bulmer_files/figure-commonmark/cell-3-output-1.png)

## Pleiotropic Trade-Offs: Smith–Hazel Versus Kempthorne–Nordskog Restricted Index

Now consider a three-trait salmonid climate-adaptation breeding matrix
comprising `thermal_ctmax`, `fecundity`, and `immune_defence`, where
elevated thermal tolerance trades off genetically against fecundity
($r_G = -0.45$) and immune defence ($r_G = -0.35$). We compare an
unconstrained Smith–Hazel index placing all economic weight on
`thermal_ctmax` (`a = [1.0, 0.0, 0.0]`) against a Kempthorne–Nordskog
restricted selection index constraining zero expected correlated erosion
in both `fecundity` and `immune_defence` (Kempthorne and Nordskog 1959).

``` julia
G3 = [
    0.42 -0.17 -0.12
    -0.17 0.34 0.06
    -0.12 0.06 0.28
]
P3 = [
    1.00 -0.10 -0.08
    -0.10 1.00 0.08
    -0.08 0.08 1.00
]
traits3 = [:thermal_ctmax, :fecundity, :immune_defence]
econ_a = [1.0, 0.0, 0.0]

idx_uncon = smith_hazel_index(G3, P3, econ_a)
idx_rest = smith_hazel_index(G3, P3, econ_a; restricted_traits = [2, 3])

md_table(
    ["Index design", "Accuracy r_IH", "dZ(CTmax)/i", "dZ(Fecundity)/i", "dZ(Immunity)/i"],
    [
        [
            "Unconstrained Smith-Hazel",
            idx_uncon.accuracy,
            idx_uncon.expected_unit_response[1],
            idx_uncon.expected_unit_response[2],
            idx_uncon.expected_unit_response[3],
        ],
        [
            "Restricted Kempthorne-Nordskog",
            idx_rest.accuracy,
            idx_rest.expected_unit_response[1],
            idx_rest.expected_unit_response[2],
            idx_rest.expected_unit_response[3],
        ],
    ],
)
```

| Index design | Accuracy r_IH | dZ(CTmax)/i | dZ(Fecundity)/i | dZ(Immunity)/i |
|:---|---:|---:|---:|---:|
| Unconstrained Smith-Hazel | 0.688 | 0.446 | -0.258 | -0.174 |
| Restricted Kempthorne-Nordskog | 0.432 | 0.28 | 0.0 | 0.0 |

Unconstrained selection on thermal tolerance drives substantial negative
pleiotropic responses in both fecundity and immune defence. The
Kempthorne–Nordskog restricted index zeros out both correlated loads to
machine precision at the cost of a modest reduction in direct thermal
gain per unit intensity.

## Captive-to-Wild $G \times E$ Attenuation and Genomic Selection Transfer ($F_{ST}$)

Finally, we simulate 12 generations of captive selection ($p = 0.15$,
$N_e = 60$) under realistic hatchery-to-wild $G \times E$
(`r_G_wild = [0.65, 0.80, 0.75]`, `wild_h2_ratio = [0.55, 0.85, 0.80]`)
(Falconer 1952) and compare phenotypic selection against genomic
selection transferred across population differentiation
$F_{ST} \in [0, 0.25]$ using
`EffectivePopulationSize.gp_transfer_accuracy`.

``` julia
prog_uncon_3 = SelectionProgramme(
    G3, P3;
    trait_names = traits3,
    economic_weights = econ_a,
    truncation_fraction = 0.15,
    n_generations = 12,
    ne = 60.0,
    bulmer = true,
    r_G_wild = [0.65, 0.80, 0.75],
    wild_h2_ratio = [0.55, 0.85, 0.80],
)
prog_rest_3 = SelectionProgramme(
    G3, P3;
    trait_names = traits3,
    economic_weights = econ_a,
    restricted_traits = [2, 3],
    truncation_fraction = 0.15,
    n_generations = 12,
    ne = 60.0,
    bulmer = true,
    r_G_wild = [0.65, 0.80, 0.75],
    wild_h2_ratio = [0.55, 0.85, 0.80],
)

tr_uncon_3 = simulate_selection_response(prog_uncon_3)
tr_rest_3 = simulate_selection_response(prog_rest_3)

fst_grid = collect(0.0:0.025:0.25)
gp_wild_gains = Float64[]
for f in fst_grid
    p_gp = SelectionProgramme(
        G3, P3;
        trait_names = traits3,
        economic_weights = econ_a,
        restricted_traits = [2, 3],
        truncation_fraction = 0.15,
        n_generations = 12,
        ne = 60.0,
        bulmer = true,
        r_G_wild = [0.65, 0.80, 0.75],
        wild_h2_ratio = [0.55, 0.85, 0.80],
        genomic_accuracy = 0.78,
        fst_transfer = f,
        gp_decay_rate = 2.5,
    )
    push!(gp_wild_gains, simulate_selection_response(p_gp).cumulative_wild_response[end, 1])
end

g12 = tr_uncon_3.generations
p3 = plot(
    g12, tr_uncon_3.mean_phenotype[:, 1];
    label = "Uncon. CTmax (lab)", color = :steelblue, ls = :dash,
    xlabel = "Generation", ylabel = "Cumulative trait change (SD units)",
    title = "(A) Captive vs. Wild G x E & Pleiotropic Load", legend = :topleft,
    ylims = (-7.0, 7.2),
)
plot!(p3, g12, tr_uncon_3.cumulative_wild_response[:, 1]; label = "Uncon. CTmax (wild)", color = :steelblue, lw = 2.5)
plot!(p3, g12, tr_rest_3.cumulative_wild_response[:, 1]; label = "Restricted CTmax (wild)", color = :teal, lw = 2.5)
plot!(p3, g12, -tr_uncon_3.pleiotropic_load; label = "Uncon. fitness load", color = :firebrick, lw = 2.5)
plot!(p3, g12, -tr_rest_3.pleiotropic_load; label = "Restricted fitness load", color = :darkorange, ls = :dot, lw = 2.2)

p4 = plot(
    fst_grid, gp_wild_gains;
    label = "Genomic selection (r0 = 0.78)", color = :purple4, lw = 2.5, marker = :circle, ms = 3.5,
    xlabel = "Population differentiation (F_ST)",
    ylabel = "12-gen wild CTmax gain (SD units)",
    title = "(B) Cross-Population GP Transfer Decay", legend = :topright,
)
hline!(p4, [tr_rest_3.cumulative_wild_response[end, 1]]; label = "Phenotypic restricted", color = :teal, ls = :dash, lw = 2.0)

fig2 = plot(p3, p4; layout = (1, 2), size = (1050, 390), margin = 5Plots.mm)
png_figure(fig2)
```

![](01_multitrait_selection_gxe_and_bulmer_files/figure-commonmark/cell-5-output-1.png)

Notice the operational crossing point in Panel (B): within the training
population ($F_{ST} = 0$), high-accuracy genomic selection
($r_{\text{within}} = 0.78$) substantially outperforms phenotypic
selection, but beyond $F_{ST} \approx 0.20$ linkage-phase decay erodes
genomic transfer accuracy below direct phenotypic selection.

## Recording the Breeding Design in a `ResilienceCore.ModelLedger`

Loading `ResilienceCore` activates
`AssistedAdaptationDesignResilienceCoreExt`, enabling machine-auditable
`DerivationEvent` capture for the restricted index, programme
specification, and simulated trajectory:

``` julia
ledger = ModelLedger(
    :salmonid_assisted_breeding,
    [
        breeding_derivation_event(idx_rest; target = :restricted_index),
        breeding_derivation_event(prog_rest_3; target = :breeding_programme),
        breeding_derivation_event(tr_rest_3; target = :breeding_trajectory),
    ],
)
println(ledger)
println("Recorded wild CTmax gain = ", round(tr_rest_3.cumulative_wild_response[end, 1]; digits = 3),
        ", residual pleiotropic load = ", round(tr_rest_3.pleiotropic_load[end]; digits = 4))
```

    ModelLedger(:salmonid_assisted_breeding, 3 events)
    Recorded wild CTmax gain = 2.135, residual pleiotropic load = 0.0

In the companion tutorial ([Outbreeding Depression, Assisted Gene Flow
Windows, and Ryman-Laikre Wild
Refuges](02_outbreeding_depression_and_agf_refuges.md)),
we examine what happens when pre-adapted donors or captive broodstocks
are translocated into wild recipient populations.

```@raw html
<div id="refs" class="references csl-bib-body hanging-indent">
```

```@raw html
<div id="ref-Bulmer1971" class="csl-entry">
```

Bulmer, M. G. 1971. “The Effect of Selection on Genetic Variability.”
*The American Naturalist* 105 (943): 201–11.
<https://doi.org/10.1086/282718>.

```@raw html
</div>
```

```@raw html
<div id="ref-Falconer1952" class="csl-entry">
```

Falconer, D. S. 1952. “The Problem of Environment and Selection.” *The
American Naturalist* 86 (830): 293–98. <https://doi.org/10.1086/281736>.

```@raw html
</div>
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
<div id="ref-Hazel1943" class="csl-entry">
```

Hazel, L. N. 1943. “The Genetic Basis for Constructing Selection
Indexes.” *Genetics* 28 (6): 476–90.
<https://doi.org/10.1093/genetics/28.6.476>.

```@raw html
</div>
```

```@raw html
<div id="ref-Kempthorne1959" class="csl-entry">
```

Kempthorne, Oscar, and Arne W. Nordskog. 1959. “Restricted Selection
Indices.” *Biometrics* 15 (1): 10–19. <https://doi.org/10.2307/2527598>.

```@raw html
</div>
```

```@raw html
<div id="ref-Lande1979" class="csl-entry">
```

Lande, Russell. 1979. “Quantitative Genetic Analysis of Multivariate
Evolution, Applied to Brain:body Size Allometry.” *Evolution* 33 (1):
402–16. <https://doi.org/10.1111/j.1558-5646.1979.tb04694.x>.

```@raw html
</div>
```

```@raw html
<div id="ref-Smith1936" class="csl-entry">
```

Smith, H. Fairfield. 1936. “A Discriminant Function for Plant
Selection.” *Annals of Eugenics* 7 (3): 240–50.
<https://doi.org/10.1111/j.1469-1809.1936.tb02143.x>.

```@raw html
</div>
```

```@raw html
</div>
```
