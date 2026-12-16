using AssistedAdaptationDesign
using EffectivePopulationSize: ryman_laikre_neutral_fraction
using Tables
using Test

@testset "Priority 2 Gaps: dynamic_broodstock_split (Endogenous Ne & Community Guardrails)" begin
    model = DynamicBroodstockModel()

    @testset "Endogenous Ne(x1(t)) feedback & Ryman-Laikre rescue hump" begin
        # Exact neutral threshold from EffectivePopulationSize: x* = 2 Ne_c / (Ne_c + Ne_w)
        x_star = ryman_laikre_neutral_fraction(model.ne_captive, model.ne_wild_baseline)
        @test x_star ≈ 2.0 * 15.0 / (15.0 + 200.0) atol = 1.0e-12

        tr_zero = simulate_dynamic_broodstock(model; stocking_fraction = 0.0, refuge_fraction = 0.0, habitat_effort = 0.0)
        tr_mod = simulate_dynamic_broodstock(model; stocking_fraction = 0.15, refuge_fraction = 0.0, habitat_effort = 0.0)
        tr_heavy = simulate_dynamic_broodstock(model; stocking_fraction = 0.80, refuge_fraction = 0.0, habitat_effort = 0.0)

        # Endogenous demographic decline makes realized harmonic Ne strictly smaller than static Ne
        @test tr_zero.harmonic_combined_ne < tr_zero.static_combined_ne
        @test tr_heavy.harmonic_combined_ne < tr_heavy.static_combined_ne

        # Non-monotonic Ryman-Laikre rescue hump:
        # Modest stocking (x = 0.15) rescues focal x1 relative to zero stocking,
        # whereas heavy stocking without refuge (x = 0.80, r = 0) collapses Ne, spikes F1, and crashes x1!
        @test tr_mod.final_x1 > tr_zero.final_x1
        @test tr_mod.copersistence_index > tr_zero.copersistence_index
        @test tr_heavy.harmonic_combined_ne < 0.20 * model.ne_wild_baseline
        @test tr_heavy.final_F1 > 0.50
        @test tr_heavy.final_x1 < 0.05

        # Protecting a 70% unstocked wild split-refuge at high stocking (x = 0.80, r = 0.70)
        # rescues effective population size, cuts inbreeding, and rescues focal abundance!
        tr_ref = simulate_dynamic_broodstock(model; stocking_fraction = 0.80, refuge_fraction = 0.70, habitat_effort = 0.0)
        @test tr_ref.harmonic_combined_ne > 3.0 * tr_heavy.harmonic_combined_ne
        @test tr_ref.final_F1 < 0.40
        @test tr_ref.final_x1 > 0.10
        @test tr_ref.final_x2 > 0.50
        @test tr_ref.copersistence_index > tr_heavy.copersistence_index
    end

    @testset "Joint genetic + community guardrails & habitat co-intervention rescue" begin
        # Unrestored habitat (uH = 0) with joint genetic (Ne_harm/Ne_w0 >= 0.5, F1 <= 0.30)
        # and community (x2 >= 0.40, x1 >= 0.20) guardrails
        res_unrest = dynamic_broodstock_split(
            model;
            min_ne_ratio = 0.50,
            max_inbreeding = 0.30,
            min_native_abundance = 0.40,
            min_focal_abundance = 0.20,
            refuge_fractions = 0.0:0.1:0.7,
            stocking_grid = 0.0:0.05:0.80,
            habitat_efforts = [0.0],
        )
        @test res_unrest isa DynamicBroodstockSplitResult
        @test res_unrest.feasible
        @test res_unrest.ne_ratio_harmonic >= 0.50 - 1.0e-9
        @test res_unrest.final_inbreeding <= 0.30 + 1.0e-9
        @test res_unrest.final_native_abundance >= 0.40 - 1.0e-9
        @test res_unrest.final_focal_abundance >= 0.20 - 1.0e-9
        @test res_unrest.optimal_trajectory !== nothing

        # Jointly allowing habitat/carrying-capacity co-intervention (uH ∈ {0, 1})
        # dramatically raises co-persistence, lowers inbreeding, and increases harmonic Ne!
        res_co = dynamic_broodstock_split(
            model;
            min_ne_ratio = 0.50,
            max_inbreeding = 0.30,
            min_native_abundance = 0.40,
            min_focal_abundance = 0.20,
            refuge_fractions = 0.0:0.1:0.7,
            stocking_grid = 0.0:0.05:0.80,
            habitat_efforts = [0.0, 1.0],
        )
        @test res_co.feasible
        @test res_co.optimal_habitat_effort == 1.0
        @test res_co.copersistence_index > res_unrest.copersistence_index + 0.40
        @test res_co.final_inbreeding < res_unrest.final_inbreeding
        @test res_co.harmonic_combined_ne > res_unrest.harmonic_combined_ne
        @test res_co.final_native_abundance > res_unrest.final_native_abundance

        # High co-persistence guardrail (min_copersistence = 0.70) is infeasible without habitat
        # restoration, yet rescued cleanly when habitat co-intervention is included!
        res_strict_no_hab = dynamic_broodstock_split(
            model;
            min_ne_ratio = 0.50,
            max_inbreeding = 0.25,
            min_copersistence = 0.70,
            refuge_fractions = [0.0, 0.3, 0.6],
            stocking_grid = 0.0:0.1:0.8,
            habitat_efforts = [0.0],
        )
        @test !res_strict_no_hab.feasible
        @test res_strict_no_hab.optimal_trajectory === nothing

        res_strict_with_hab = dynamic_broodstock_split(
            model;
            min_ne_ratio = 0.50,
            max_inbreeding = 0.25,
            min_copersistence = 0.70,
            refuge_fractions = [0.0, 0.3, 0.6],
            stocking_grid = 0.0:0.1:0.8,
            habitat_efforts = [0.0, 1.0],
        )
        @test res_strict_with_hab.feasible
        @test res_strict_with_hab.optimal_habitat_effort == 1.0
        @test res_strict_with_hab.copersistence_index >= 0.70
        @test res_strict_with_hab.final_inbreeding <= 0.25

        # Custom community_guardrail predicate
        res_custom = dynamic_broodstock_split(
            model;
            min_ne_ratio = 0.50,
            max_inbreeding = 0.25,
            community_guardrail = tr -> tr.final_x2 >= 0.90 && tr.final_R >= 0.80,
            refuge_fractions = [0.0, 0.5],
            stocking_grid = 0.0:0.05:0.30,
            habitat_efforts = [0.0, 1.0],
        )
        @test res_custom.feasible
        @test res_custom.optimal_trajectory.final_x2 >= 0.90
        @test res_custom.optimal_trajectory.final_R >= 0.80
    end

    @testset "Generic simulator callback adapter, Tables.jl & Base.show" begin
        # Custom callback sim_fn(x, r, uH)
        sim_cb = (x, r, uH) -> begin
            x_eff = (1.0 - r) * x
            ne_h = 200.0 / (1.0 + 6.0 * x_eff^2) * (0.65 + 0.35 * uH)
            F1 = 0.10 + 0.45 * x_eff^2 - 0.05 * uH
            x1 = clamp(0.4 + 0.6 * x_eff + 0.3 * uH - 0.5 * F1, 0.0, 1.5)
            x2 = clamp(0.8 - 0.7 * x_eff + 0.3 * uH, 0.0, 1.5)
            return (;
                harmonic_ne = ne_h,
                final_inbreeding = clamp(F1, 0.0, 1.0),
                final_focal = x1,
                final_native = x2,
                copersistence = min(x1, x2),
            )
        end
        res_cb = dynamic_broodstock_split(
            sim_cb, 200.0, 15.0;
            min_ne_ratio = 0.50,
            max_inbreeding = 0.25,
            min_native_abundance = 0.50,
            refuge_fractions = [0.0, 0.5],
            stocking_grid = 0.0:0.1:0.8,
            habitat_efforts = [0.0, 1.0],
        )
        @test res_cb.feasible
        @test res_cb.optimal_habitat_effort == 1.0
        @test res_cb.ne_ratio_harmonic >= 0.50
        @test res_cb.final_inbreeding <= 0.25
        @test res_cb.final_native_abundance >= 0.50

        # Tables.jl on DynamicBroodstockTrajectory and DynamicBroodstockSplitResult
        tr = simulate_dynamic_broodstock(model; stocking_fraction = 0.10, refuge_fraction = 0.20, habitat_effort = 1.0)
        @test Tables.istable(typeof(tr))
        @test length(collect(Tables.rows(tr))) == length(tr.t)
        @test haskey(Tables.columns(tr), :ne_combined)

        @test Tables.istable(typeof(res_cb))
        @test length(collect(Tables.rows(res_cb))) == length(res_cb.grid)
        @test haskey(Tables.columns(res_cb), :harmonic_combined_ne)

        # Plain-text show output
        @test occursin("DynamicBroodstockTrajectory", sprint(show, MIME("text/plain"), tr))
        @test occursin("DynamicBroodstockSplitResult", sprint(show, MIME("text/plain"), res_cb))

        # Validation errors
        @test_throws AdaptationDomainError DynamicBroodstockModel(; ne_captive = -5.0)
        @test_throws AdaptationDomainError simulate_dynamic_broodstock(model; refuge_fraction = 1.0)
        @test_throws AdaptationDomainError dynamic_broodstock_split(model; min_ne_ratio = 0.0)
    end
end
