using AssistedAdaptationDesign
using Tables: Tables
using Test

@testset "Outbreeding Depression & Hybrid Breakdown (Lynch 1991 & DMI)" begin
    @testset "Lynch (1991) exact F_infinity and F2 coefficients & heterosis vs breakdown" begin
        # Classic coadapted parental complexes (aa = 0.30) + dominance heterosis (d = 0.40)
        mod = LynchEpistasisModel(1.0, 0.2, 0.4, 0.3, 0.05, 0.1)
        p1 = hybrid_generation_mean(mod, :P1)
        p2 = hybrid_generation_mean(mod, :P2)
        midp = 0.5 * (p1 + p2)
        f1 = hybrid_generation_mean(mod, :F1)
        f2 = hybrid_generation_mean(mod, :F2)
        bc1 = hybrid_generation_mean(mod, :BC1)
        bc2 = hybrid_generation_mean(mod, :BC2)
        f3 = hybrid_generation_mean(mod, :F3)
        f5 = hybrid_generation_mean(mod, :Fn; n = 5)

        @test isapprox(p1, 1.0 + 0.2 + 0.3; atol = 1.0e-14)
        @test isapprox(p2, 1.0 - 0.2 + 0.3; atol = 1.0e-14)
        @test isapprox(midp, 1.3; atol = 1.0e-14)
        # F1 exhibits positive heterosis over midparent (1.50 > 1.30)
        @test isapprox(f1, 1.5; atol = 1.0e-14)
        @test f1 > midp
        # F2 suffers classic outbreeding hybrid breakdown below midparent (1.225 < 1.30)!
        @test isapprox(f2, 1.0 + 0.2 + 0.025; atol = 1.0e-14)
        @test f2 < midp
        # Exact BC1, BC2, selfed F3, selfed F5
        @test isapprox(bc1, 1.0 + 0.1 + 0.2 + 0.075 + 0.0125 + 0.025; atol = 1.0e-14)
        @test isapprox(bc2, 1.0 - 0.1 + 0.2 + 0.075 - 0.0125 + 0.025; atol = 1.0e-14)
        @test isapprox(f3, 1.0 + 0.1 + 0.1 / 16.0; atol = 1.0e-14)
        @test isapprox(f5, 1.0 + 0.4 * 0.5^4 + 0.1 * 0.25^4; atol = 1.0e-14)
        @test f5 < f3 < f2 < f1

        # Exact equivalence between F_infinity metric and Lynch (1991) F2-centred metric!
        mu0 = mod.z0 + 0.5 * mod.d + 0.25 * mod.dd
        alpha1 = mod.a + 0.5 * mod.ad
        delta1 = 0.5 * mod.d + 0.5 * mod.dd
        alpha2 = mod.aa
        a1d1 = 0.5 * mod.ad
        delta2 = 0.25 * mod.dd
        mod_f2 = LynchEpistasisModel(mu0, alpha1, delta1, alpha2, a1d1, delta2; metric = :F2)
        for g in (:P1, :P2, :F1, :F2, :BC1, :BC2, :F3, :Fn)
            @test isapprox(
                hybrid_generation_mean(mod, g; n = 6),
                hybrid_generation_mean(mod_f2, g; n = 6);
                atol = 1.0e-13,
            )
        end

        # Linkage (c < 0.5) retains coadapted parental aa complexes in F2 and random-mating F3
        mod_linked = LynchEpistasisModel(1.0, 0.2, 0.4, 0.3, 0.0, 0.1; recombination_rate = 0.1)
        @test hybrid_generation_mean(mod_linked, :F2) > hybrid_generation_mean(mod, :F2)
        @test hybrid_generation_mean(mod_linked, :F3; mating = :random) <
            hybrid_generation_mean(mod_linked, :F2; mating = :random)

        # WLS joint-scaling fit recovers exact 6 parameters and rejects additive-dominance null
        gens = [:P1, :P2, :F1, :F2, :BC1, :BC2, :F3]
        obs = Float64[hybrid_generation_mean(mod, g) for g in gens]
        ses = fill(0.01, length(gens))
        fit_full = fit_lynch_epistasis(gens, obs, ses; epistasis = true)
        @test isapprox(fit_full.model.z0, mod.z0; atol = 1.0e-11)
        @test isapprox(fit_full.model.a, mod.a; atol = 1.0e-11)
        @test isapprox(fit_full.model.d, mod.d; atol = 1.0e-11)
        @test isapprox(fit_full.model.aa, mod.aa; atol = 1.0e-11)
        @test isapprox(fit_full.model.ad, mod.ad; atol = 1.0e-11)
        @test isapprox(fit_full.model.dd, mod.dd; atol = 1.0e-11)
        @test fit_full.chi_squared < 1.0e-20
        @test fit_full.f1_heterosis > 0.0
        @test fit_full.f2_breakdown > 0.0

        fit_null = fit_lynch_epistasis(gens, obs, ses; epistasis = false)
        @test fit_null.df == 4
        @test fit_null.chi_squared > 100.0
        @test fit_null.p_value < 1.0e-10
    end

    @testset "Orr (1995) snowball, Turelli-Orr (2000) DMI breakdown & purging" begin
        dmi = DMIModel(; K = 20.0, p_dmi = 0.05, h0 = 0.0, h1 = 0.5, h2 = 1.0, s = 0.15)
        # Orr snowball: I(K) = 0.5 * p_dmi * K * (K - 1) = 0.5 * 0.05 * 20 * 19 = 9.5
        @test isapprox(dmi.n_incompatibilities, 9.5; atol = 1.0e-14)

        sc_p1 = dmi_breakdown_score(dmi, :P1)
        sc_f1 = dmi_breakdown_score(dmi, :F1)
        sc_f2 = dmi_breakdown_score(dmi, :F2)
        sc_bc = dmi_breakdown_score(dmi, :BC1)

        @test sc_p1.total_score == 0.0
        @test sc_f1.p0 == 1.0 && sc_f1.total_score == 0.0 # recessive DMIs spare F1!
        @test isapprox(sc_f2.p0, 0.25; atol = 1.0e-14)
        @test isapprox(sc_f2.p1, 0.25; atol = 1.0e-14)
        @test isapprox(sc_f2.p2, 1.0 / 16.0; atol = 1.0e-14)
        @test isapprox(sc_f2.unit_score, 0.25 * 0.5 + 1.0 / 16.0; atol = 1.0e-14)
        @test isapprox(sc_bc.p0, 0.25; atol = 1.0e-14)
        @test isapprox(sc_bc.p1, 0.25; atol = 1.0e-14)
        @test sc_bc.p2 == 0.0

        @test isapprox(dmi_generation_fitness(dmi, :F1), 1.0; atol = 1.0e-14)
        @test dmi_generation_fitness(dmi, :F2) < dmi_generation_fitness(dmi, :BC1) < 1.0

        # Simulate purging from F1: generation 1 matches F1, generation 2 matches exact two-locus F2!
        tr_f1 = simulate_hybrid_breakdown(dmi; n_generations = 40, start = :F1)
        @test isapprox(tr_f1.mean_fitness[1], dmi_generation_fitness(dmi, :F1; exact_two_locus = true); atol = 1.0e-13)
        @test isapprox(tr_f1.mean_fitness[2], dmi_generation_fitness(dmi, :F2; exact_two_locus = true); atol = 1.0e-13)
        @test tr_f1.min_fitness_generation >= 2
        # Selection purges incompatible haplotypes so fitness recovers over generations!
        @test tr_f1.final_fitness > tr_f1.min_fitness

        # Asymmetric admixture (20% donor into 80% resident) purges minority derived allele B rapidly
        dmi_single = DMIModel(; n_incompatibilities = 1.0, h0 = 0.05, h1 = 0.5, h2 = 1.0, s = 0.4)
        tr_asym = simulate_hybrid_breakdown(
            dmi_single; n_generations = 60, initial_admixture = 0.2, start = :admixed,
        )
        @test tr_asym.freq_B[end] < 0.05
        @test tr_asym.final_fitness > 0.99
        @test Tables.istable(typeof(tr_asym))
        @test length(Tables.rows(tr_asym)) == 60

        @test_throws AdaptationDomainError LynchEpistasisModel(0.0, 0.0, 0.0, 0.0, 0.0, 0.0; recombination_rate = 0.6)
        @test_throws AdaptationDomainError hybrid_generation_mean(LynchEpistasisModel(1.0, 0.1, 0.2, 0.3, 0.0, 0.0), :INVALID)
        @test_throws AdaptationDomainError DMIModel(; h0 = 1.5)
    end
end
