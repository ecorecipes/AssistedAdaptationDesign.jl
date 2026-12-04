using AssistedAdaptationDesign
using DecisionAnalysis: DecisionAnalysis, AbstractStudyDesign, DecisionProblem,
    ImportanceSampling, PayoffTable, SampleBelief, SummaryStatistics, evpi, evsi,
    simulate_study, study_loglikelihood
using ModelProvenance: EvidenceLedger, KnowledgeGap, LiteratureParameter, verify_provenance
using PopulationViability: GeneticRescueSpec, StochasticPVAModel, simulate_genetic_rescue
using Random: Xoshiro
using ResilienceCore: DerivationEvent, ModelLedger
using Test

@testset "Weak-Dependency Extensions" begin
    @testset "DecisionAnalysis extension: PhenotypingStudy & phenotyping_enbs_curve" begin
        rng = Xoshiro(601)
        n_draws = 600
        # Prior over unknown narrow-sense heritability h2 ~ Uniform(0.02, 0.65)
        h2_draws = 0.02 .+ 0.63 .* rand(rng, n_draws)
        belief = SampleBelief((; h2 = h2_draws))

        # Two management actions:
        # - :standard_restoration -> safe baseline payoff 0.50
        # - :selective_breeding   -> payoff -0.15 + 1.8 * h2 (worthwhile iff h2 > 0.361)
        Q = Matrix{Float64}(undef, 2, n_draws)
        for j in 1:n_draws
            Q[1, j] = 0.5
            Q[2, j] = -0.15 + 1.8 * h2_draws[j]
        end
        payoff = PayoffTable(
            Q;
            actions = [:standard_restoration, :selective_breeding],
            states = [Symbol("s$j") for j in 1:n_draws],
        )
        dp = DecisionProblem(payoff, belief)

        # Test PhenotypingStudy <: AbstractStudyDesign (half-sib & parent-offspring)
        st_hs = phenotyping_study(:h2; n_families = 25, offspring_per_family = 12, design = :half_sib)
        @test st_hs isa AbstractStudyDesign
        d_hs = simulate_study(Xoshiro(11), st_hs, (; h2 = 0.35))
        @test haskey(d_hs, :log_f_ratio)
        ll_true = study_loglikelihood(st_hs, d_hs, (; h2 = 0.35))
        ll_low = study_loglikelihood(st_hs, d_hs, (; h2 = 0.01))
        @test isfinite(ll_true) && isfinite(ll_low)

        st_hs_kvp = phenotyping_study(
            :h2; n_families = 25, offspring_per_family = 12, design = :half_sib, known_vp = true,
        )
        d_kvp = simulate_study(Xoshiro(12), st_hs_kvp, (; h2 = 0.35))
        @test haskey(d_kvp, :ms_s) && haskey(d_kvp, :ms_w)
        @test isfinite(study_loglikelihood(st_hs_kvp, d_kvp, (; h2 = 0.35)))

        st_po = phenotyping_study(:h2; n_families = 30, offspring_per_family = 5, design = :parent_offspring)
        d_po = simulate_study(Xoshiro(13), st_po, (; h2 = 0.35))
        @test haskey(d_po, :h2_hat)
        @test isfinite(study_loglikelihood(st_po, d_po, (; h2 = 0.35)))

        # EVSI bounds: 0 <= EVSI <= EVPI for both ImportanceSampling and SummaryStatistics
        v_evpi = Float64(evpi(dp))
        v_is = evsi(dp, ImportanceSampling(dp, st_hs; seed = 7, datasets = 200)).value
        v_ss = evsi(dp, SummaryStatistics(dp, st_hs; seed = 7)).value
        @test 0.0 < v_is <= v_evpi + 0.02
        @test 0.0 < v_ss <= v_evpi + 0.03

        # phenotyping_enbs_curve across family counts
        res_enbs = phenotyping_enbs_curve(
            dp, :h2;
            family_counts = [5, 15, 30, 60],
            offspring_per_family = 12,
            design = :half_sib,
            setup_cost = 0.005,
            per_family_cost = 0.001,
            seed = 21,
            datasets = 200,
        )
        @test length(res_enbs.curve) == 4
        # EVSI increases from 5 to 60 families
        @test res_enbs.curve[end].evsi > res_enbs.curve[1].evsi
        @test res_enbs.optimal.n in (5, 15, 30, 60)
        @test isapprox(Float64(res_enbs.evpi), v_evpi; rtol = 1.0e-12)
    end

    @testset "PopulationViability extension: agf_to_genetic_rescue_spec" begin
        U = [0.35 0.0; 0.3 0.72]
        F = [0.0 1.4; 0.0 0.0]
        pva_model = StochasticPVAModel(U, F; carrying_capacity = 400.0, env_sd_survival = 0.08)
        agf = AssistedGeneFlowModel(;
            migration_rate = 0.05, ne_nc_ratio = 0.25, N0 = 120.0, n_generations = 25,
        )
        dmi = DMIModel(; K = 15.0, p_dmi = 0.03, h0 = 0.0, h1 = 0.4, h2 = 1.0, s = 0.1)

        spec = agf_to_genetic_rescue_spec(
            agf, pva_model;
            n0 = [60.0, 60.0], dmi_model = dmi, n_reps = 40, frequency = 5,
        )
        @test spec isa GeneticRescueSpec
        @test isapprox(spec.pulse_size, 0.05 * 120.0; rtol = 1.0e-12)
        @test spec.outbreeding_penalty > 0.0
        @test isapprox(
            spec.outbreeding_penalty,
            1.0 - dmi_generation_fitness(dmi, :F2; exact_two_locus = true);
            rtol = 1.0e-12,
        )
        sim = simulate_genetic_rescue(spec; rng = Xoshiro(701))
        @test 0.0 <= sim.rescued_extinction_prob <= 1.0
        @test 0.0 <= sim.baseline_extinction_prob <= 1.0
    end

    @testset "ModelProvenance extension: heritability_to_literature_parameter" begin
        rng = Xoshiro(801)
        x = randn(rng, 100)
        y = 0.35 .* x .+ 0.8 .* randn(rng, 100)
        est = estimate_heritability(x, y; method = :parent_offspring)

        lp_emp = heritability_to_literature_parameter(
            est, :thermal_h2;
            grade = :empirical,
            citation_keys = ["AquaAdapt2026"],
            source_system = "Windermere Salvelinus alpinus",
        )
        @test lp_emp isa LiteratureParameter
        @test lp_emp.grade === :empirical
        @test 0.0 <= lp_emp.lower <= lp_emp.value <= lp_emp.upper <= 1.0

        lp_proxy = heritability_to_literature_parameter(
            est, :charr_proxy_h2;
            grade = :proxy_taxon,
            citation_keys = ["Anttila2013"],
            source_system = "Salmo salar",
            transfer_bias_note = "Congeneric hatchery proxy",
        )
        @test lp_proxy.grade === :proxy_taxon

        lp_gap = heritability_to_literature_parameter(
            :sphagnum_drought_h2, 0.25, 0.02, 0.55;
            grade = :knowledge_gap,
            source_system = "UK Sphagnum papillosum",
        )
        @test lp_gap.grade === :knowledge_gap

        gap = KnowledgeGap(
            :gap_sphagnum_h2, :sphagnum_drought_h2,
            "Drought heritability unmeasured in UK Sphagnum.",
            "Controls selective breeding payoff.",
            "Bounded prior + PhenotypingStudy EVSI.",
            "30-family common-garden drought trial.",
            :high,
        )
        ledger = EvidenceLedger(
            :assisted_adaptation_demo, "Assisted Adaptation Ledger", "UK uplands",
            [lp_emp, lp_proxy, lp_gap], [gap], ["AquaAdapt2026", "Anttila2013"],
            "Test ledger",
        )
        @test verify_provenance(ledger).id === :assisted_adaptation_demo
    end

    @testset "ResilienceCore extension: breeding_derivation_event" begin
        G = [0.4 -0.1; -0.1 0.3]
        P = [1.0 -0.05; -0.05 1.0]
        prog = SelectionProgramme(G, P; economic_weights = [1.0, 0.0], n_generations = 5)
        tr = simulate_selection_response(prog)
        idx = smith_hazel_index(G, P, [1.0, 0.0]; restricted_traits = [2])
        lynch = LynchEpistasisModel(1.0, 0.1, 0.3, 0.2, 0.0, 0.05)
        dmi = DMIModel(; K = 15.0, p_dmi = 0.02, s = 0.1)
        agf = AssistedGeneFlowModel(; migration_rate = 0.05)
        split = optimal_broodstock_split(300.0, 20.0, (x, r) -> (1 - r) * x + 0.2 * r)
        rng = Xoshiro(901)
        xp = randn(rng, 40)
        est = estimate_heritability(xp, 0.3 .* xp .+ randn(rng, 40))

        events = DerivationEvent[
            breeding_derivation_event(prog),
            breeding_derivation_event(tr),
            breeding_derivation_event(idx),
            breeding_derivation_event(lynch),
            breeding_derivation_event(dmi),
            breeding_derivation_event(agf),
            breeding_derivation_event(split),
            breeding_derivation_event(est),
        ]
        @test length(events) == 8
        @test all(e -> e isa DerivationEvent, events)
        ledger = ModelLedger(:assisted_adaptation_pipeline, events)
        @test length(ledger.events) == 8
    end
end
