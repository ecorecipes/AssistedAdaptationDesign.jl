using AssistedAdaptationDesign
using EcologicalInterfaces: apply_action, outcome, simulate, with_parameters
using EffectivePopulationSize: ryman_laikre_ne, ryman_laikre_neutral_fraction
using Tables: Tables
using Test

@testset "Assisted Gene Flow (AGF) & Ryman-Laikre Split-Population Refuges" begin
    @testset "AGF rescue vs climate extinction vs swamping bounds" begin
        # Climate velocity exceeds local evolutionary capacity without AGF,
        # while warm-preadapted donor (delta_theta = +2.0) creates a strict interior safe window [m_min, m_max]!
        agf_no = AssistedGeneFlowModel(;
            r_max = 0.35, carrying_capacity = 1000.0, omega2 = 6.0,
            V_A0 = 0.25, V_E = 0.75, V_M = 0.002,
            v_climate = 0.16, donor_mismatch = 2.0, migration_rate = 0.0,
            N0 = 300.0, n_generations = 80,
        )
        bounds = critical_migration_bounds(agf_no)
        @test bounds.requires_agf
        @test bounds.rescue_feasible
        @test bounds.swamping_risk
        @test 0.0 < bounds.m_min < bounds.m_opt < bounds.m_max < 1.0
        @test bounds.no_agf_growth_rate < 0.0
        @test bounds.max_growth_rate > 0.0
        @test isapprox(bounds.zero_lag_migration, 0.16 / (0.16 + 2.0); rtol = 1.0e-12)

        # Simulate 3 regimes: no AGF (extinct), optimal AGF (persists), excessive AGF (swamped)
        tr_no = simulate_agf(agf_no)
        agf_opt = with_parameters(agf_no, (; migration_rate = bounds.m_opt))
        tr_opt = simulate_agf(agf_opt)
        agf_swamp = apply_action(agf_no, (; migration_rate = 0.9))
        tr_swamp = simulate_agf(agf_swamp)

        @test !tr_no.persisted
        @test tr_opt.persisted
        @test tr_opt.final_abundance > 100.0
        @test tr_swamp.final_abundance < tr_opt.final_abundance

        # Outbreeding penalty shrinks the safe migration window
        agf_out = with_parameters(agf_no, (; outbreeding_penalty = 0.25))
        b_out = critical_migration_bounds(agf_out)
        @test b_out.max_growth_rate < bounds.max_growth_rate

        # EcologicalInterfaces adapter & Tables.jl
        tr_sim = simulate(agf_opt)
        out = outcome(agf_opt, tr_sim)
        @test out.persisted == 1.0
        @test Tables.istable(typeof(tr_opt))
        @test length(Tables.rows(tr_opt)) == 81
    end

    @testset "Ryman-Laikre split-population broodstock & refuge optimisation" begin
        ne_wild = 500.0
        ne_captive = 25.0

        # Exact Ryman-Laikre identities in grid:
        # 1) At r = 0, combined_ne == ryman_laikre_ne(x, ne_captive, ne_wild).value
        # 2) At x = 0, combined_ne == ne_wild for every refuge fraction r
        gain_fn(x, r) = (1.0 - r) * (0.4 + 0.55 * (1.0 - exp(-4.0 * x))) + r * 0.52
        res = optimal_broodstock_split(
            ne_wild, ne_captive, gain_fn;
            min_ne_ratio = 0.5,
            refuge_fractions = 0.0:0.1:0.8,
            stocking_grid = 0.0:0.05:1.0,
        )
        @test res.feasible
        @test res.ne_ratio >= 0.5 - 1.0e-9
        @test res.combined_ne >= 0.5 * ne_wild - 1.0e-7

        for row in res.grid
            if row.refuge_fraction == 0.0
                expected = ryman_laikre_ne(row.stocking_fraction, ne_captive, ne_wild).value
                @test isapprox(row.combined_ne, expected; rtol = 1.0e-12)
            end
            if row.stocking_fraction == 0.0
                @test isapprox(row.combined_ne, ne_wild; rtol = 1.0e-12)
            end
        end

        # Verify neutral threshold consistency at r = 0
        x_neut = ryman_laikre_neutral_fraction(ne_captive, ne_wild)
        @test isapprox(ryman_laikre_ne(x_neut, ne_captive, ne_wild).value, ne_wild; rtol = 1.0e-12)

        # Monotone increasing gain in x with tight Ne constraint activates guardrail & selects positive refuge when refuge improves insurance
        gain_ins(x, r) = 0.55 * (1.0 - r) * x + 0.35 * sqrt(r)
        res_ins = optimal_broodstock_split(
            ne_wild, ne_captive, gain_ins;
            min_ne_ratio = 0.6,
            refuge_fractions = 0.0:0.05:0.8,
        )
        @test res_ins.feasible
        @test res_ins.optimal_refuge_fraction > 0.0
        @test res_ins.ne_ratio >= 0.6 - 1.0e-9

        # 1-argument gain function also works
        res_1arg = optimal_broodstock_split(
            ne_wild, ne_captive, x_eff -> 1.0 - exp(-5.0 * x_eff);
            min_ne_ratio = 0.5,
        )
        @test res_1arg.feasible
        @test res_1arg.ne_ratio >= 0.5 - 1.0e-9
        @test Tables.istable(typeof(res_1arg))
        @test length(Tables.rows(res_1arg)) == length(res_1arg.grid)

        # Infeasible min_ne_ratio (> maximum possible (ne_w + ne_c)/ne_w)
        res_infeas = optimal_broodstock_split(
            ne_wild, ne_captive, (x, r) -> x; min_ne_ratio = 1.2,
        )
        @test !res_infeas.feasible
        @test isnan(res_infeas.optimal_objective)

        @test_throws AdaptationDomainError AssistedGeneFlowModel(; migration_rate = 1.5)
        @test_throws AdaptationDomainError optimal_broodstock_split(100.0, 10.0, (x, r) -> x; refuge_fractions = [1.0])
    end
end
