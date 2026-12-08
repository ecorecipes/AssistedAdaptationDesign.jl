using AssistedAdaptationDesign
using EffectivePopulationSize: PedigreeData, pedigree_kinship
using LinearAlgebra: cholesky, Symmetric
using Random: Xoshiro
using Statistics: mean, std
using Test

@testset "Heritability Estimation & Phenotyping Study Power" begin
    @testset "Parent-offspring regression (:midparent and :single_parent)" begin
        rng = Xoshiro(101)
        n = 400
        h2_true = 0.45
        p1 = randn(rng, n)
        p2 = randn(rng, n)
        midp = 0.5 .* (p1 .+ p2)
        # Offspring = h2 * midparent + sqrt(1 - 0.5 * h2^2) * eps
        off = h2_true .* midp .+ sqrt(1.0 - 0.5 * h2_true^2) .* randn(rng, n)

        est_mp = estimate_heritability(midp, off; method = :parent_offspring, parent_type = :midparent)
        @test est_mp.method === :parent_offspring
        @test abs(est_mp.h2 - h2_true) < 3.0 * est_mp.se
        @test est_mp.ci_lower < h2_true < est_mp.ci_upper
        @test est_mp.n_obs == n

        est_sp = estimate_heritability(p1, off; method = :parent_offspring, parent_type = :single_parent)
        @test abs(est_sp.h2 - h2_true) < 3.0 * est_sp.se
        @test est_sp.se > est_mp.se # single-parent doubles slope SE
    end

    @testset "One-way & nested paternal half-sib ANOVA" begin
        rng = Xoshiro(202)
        h2_true = 0.4
        S = 60
        n_per_sire = 25
        sig_s = sqrt(h2_true / 4.0)
        sig_w = sqrt(1.0 - h2_true / 4.0)
        sires = Int[]
        y = Float64[]
        for s in 1:S
            u_s = sig_s * randn(rng)
            for _ in 1:n_per_sire
                push!(sires, s)
                push!(y, 10.0 + u_s + sig_w * randn(rng))
            end
        end
        est_hs = estimate_heritability(sires, y; method = :half_sib)
        @test est_hs.method === :half_sib
        @test est_hs.n_families == S
        @test est_hs.n_obs == S * n_per_sire
        @test abs(est_hs.h2 - h2_true) < 3.0 * est_hs.se
        @test isapprox(est_hs.va / est_hs.vp, est_hs.h2; rtol = 1.0e-12)

        # Nested sire / dam design with dominance variance V_D = 0.20, V_A = 0.36, V_E = 0.44
        rng2 = Xoshiro(303)
        S2 = 50
        D_per_S = 4
        n_per_D = 12
        va_t, vd_t, ve_t = 0.36, 0.2, 0.44
        sig_s2 = sqrt(0.25 * va_t)
        sig_d2 = sqrt(0.25 * va_t + 0.25 * vd_t)
        sig_w2 = sqrt(0.5 * va_t + 0.75 * vd_t + ve_t)
        s_vec = Int[]
        d_vec = Int[]
        y_vec = Float64[]
        dam_id = 0
        for s in 1:S2
            us = sig_s2 * randn(rng2)
            for _ in 1:D_per_S
                dam_id += 1
                ud = sig_d2 * randn(rng2)
                for _ in 1:n_per_D
                    push!(s_vec, s)
                    push!(d_vec, dam_id)
                    push!(y_vec, 5.0 + us + ud + sig_w2 * randn(rng2))
                end
            end
        end
        est_nest = estimate_heritability(s_vec, y_vec; dam = d_vec, method = :half_sib)
        @test est_nest.n_families == S2
        @test est_nest.n_obs == S2 * D_per_S * n_per_D
        @test abs(est_nest.h2 - va_t) < 3.0 * est_nest.se
        @test est_nest.vd > 0.0
    end

    @testset "REML Animal Model with PedigreeData, covariates, missing data & BLUP" begin
        # Build a 3-generation pedigree with founders, F1 half-sibs, and F2 inbred descendants
        rng = Xoshiro(404)
        ids = Int[]
        sires = Int[]
        dams = Int[]
        # Generation 0: 20 founders (1..10 males, 11..20 females)
        for i in 1:20
            push!(ids, i)
            push!(sires, 0)
            push!(dams, 0)
        end
        # Generation 1: 80 offspring (each male mated to 2 females, 4 offspring per mating)
        next_id = 21
        for m in 1:10
            for k in 0:1
                f = 11 + mod(m - 1 + k, 10)
                for _ in 1:4
                    push!(ids, next_id)
                    push!(sires, m)
                    push!(dams, f)
                    next_id += 1
                end
            end
        end
        # Generation 2: 120 offspring (random matings among gen 1 -> realistic inbreeding!)
        for _ in 1:120
            s = rand(rng, 21:60)
            d = rand(rng, 61:100)
            push!(ids, next_id)
            push!(sires, s)
            push!(dams, d)
            next_id += 1
        end
        ped = PedigreeData(ids, sires, dams)
        A = pedigree_relationship_matrix(ped)
        @test isapprox(A, 2.0 .* pedigree_kinship(ped); atol = 1.0e-15)
        @test size(A) == (220, 220)

        # Simulate phenotypes y = 2.0 + 1.5*x + u + e with V_A = 0.6, V_E = 0.9 (h^2 = 0.4)
        L_A = cholesky(Symmetric(A + 1.0e-12 * one(A))).L
        u_true = sqrt(0.6) .* (L_A * randn(rng, 220))
        x_cov = randn(rng, 220)
        X = hcat(ones(220), x_cov)
        y = 2.0 .+ 1.5 .* x_cov .+ u_true .+ sqrt(0.9) .* randn(rng, 220)

        est_am = estimate_heritability(ped, y; X = X, method = :animal_model)
        @test est_am.method === :animal_model
        @test est_am.converged
        @test est_am.n_obs == 220
        @test est_am.n_families == 220
        @test abs(est_am.h2 - 0.4) < 3.0 * est_am.se
        @test abs(est_am.fixed_effects[1] - 2.0) < 0.4
        @test abs(est_am.fixed_effects[2] - 1.5) < 0.25
        @test length(est_am.breeding_values) == 220
        # BLUP breeding values correlate strongly with true breeding values
        cor_ebv = mean(
            (est_am.breeding_values .- mean(est_am.breeding_values)) .*
                (u_true .- mean(u_true))
        ) / (std(est_am.breeding_values) * std(u_true))
        @test cor_ebv > 0.55

        # Missing phenotypes (unphenotyped founders 1:20) still produce BLUP EBVs for all 220!
        y_miss = Vector{Union{Missing, Float64}}(y)
        for i in 1:20
            y_miss[i] = missing
        end
        est_miss = estimate_heritability(ped, y_miss; X = X)
        @test est_miss.n_obs == 200
        @test length(est_miss.breeding_values) == 220
        @test all(isfinite, est_miss.breeding_values)

        # Relationship-matrix direct dispatch matches PedigreeData dispatch identically
        est_A = estimate_heritability(A, y; X = X)
        @test isapprox(est_A.h2, est_am.h2; atol = 1.0e-12)
        @test isapprox(est_A.se, est_am.se; atol = 1.0e-12)
        @test isapprox(est_A.loglik, est_am.loglik; atol = 1.0e-12)
    end

    @testset "Phenotyping study power (exact analytical vs Monte Carlo)" begin
        p_hs = phenotyping_study_power(
            0.35, 30, 12; design = :half_sib, alpha = 0.05, n_mc = 4000, rng = Xoshiro(505),
        )
        @test 0.5 < p_hs.power < 1.0
        @test abs(p_hs.power - p_hs.mc_power) < 0.03
        @test abs(p_hs.se - p_hs.mc_se) < 0.03

        # Power increases strictly with family count
        p_hs_big = phenotyping_study_power(0.35, 60, 12; design = :half_sib)
        @test p_hs_big.power > p_hs.power
        @test p_hs_big.se < p_hs.se

        # Null h2 = 0 has exact Type I error == alpha!
        p_null = phenotyping_study_power(0.0, 25, 10; design = :half_sib, alpha = 0.05)
        @test isapprox(p_null.power, 0.05; atol = 1.0e-12)

        # Nested half-sib, full-sib, and parent-offspring exact vs MC
        p_nest = phenotyping_study_power(
            0.4, 25, 8; design = :half_sib, dams_per_sire = 3, n_mc = 3000, rng = Xoshiro(506),
        )
        @test abs(p_nest.power - p_nest.mc_power) < 0.03

        p_fs = phenotyping_study_power(
            0.3, 25, 10; design = :full_sib, n_mc = 3000, rng = Xoshiro(507),
        )
        @test abs(p_fs.power - p_fs.mc_power) < 0.03

        p_po = phenotyping_study_power(
            0.35, 40, 4; design = :parent_offspring, n_mc = 4000, rng = Xoshiro(508),
        )
        @test abs(p_po.power - p_po.mc_power) < 0.03
        @test abs(p_po.se - p_po.mc_se) < 0.02

        @test_throws AdaptationDomainError phenotyping_study_power(1.2, 20, 10)
        @test_throws AdaptationDomainError phenotyping_study_power(0.3, 2, 10)
        @test_throws AdaptationDomainError phenotyping_study_power(0.3, 20, 10; method = :bogus)
        @test_throws AdaptationDomainError phenotyping_study_power(0.3, 20, 10; h2_min = -0.1)
        @test_throws AdaptationDomainError phenotyping_study_power(0.3, 20, 10; n_quad = 4)
    end

    @testset "Exact 1D Gauss-Legendre quadrature for finite-sample heritability moments & power" begin
        # 1. One-way half-sib & full-sib: quadrature accuracy (< 1e-10 vs high-order 256-node ref)
        #    and exact agreement with large-MC simulation for both clamped & unclamped estimators
        for (des, h2, S, n) in (
                (:half_sib, 0.2, 12, 8),
                (:half_sib, 0.75, 10, 6),
                (:full_sib, 0.25, 14, 6),
                (:full_sib, 0.8, 12, 5),
            )
            for cl in (true, false)
                q64 = phenotyping_study_power(
                    h2, S, n; design = des, h2_min = 0.15, clamp_h2 = cl, n_quad = 64
                )
                q256 = phenotyping_study_power(
                    h2, S, n; design = des, h2_min = 0.15, clamp_h2 = cl, n_quad = 256
                )
                @test isapprox(q64.finite_sample_power, q256.finite_sample_power; atol = 1.0e-13)
                @test isapprox(q64.finite_sample_mean_h2, q256.finite_sample_mean_h2; atol = 1.0e-10)
                @test isapprox(q64.finite_sample_se, q256.finite_sample_se; atol = 1.0e-10)
                @test isapprox(q64.finite_sample_mse, q256.finite_sample_mse; atol = 1.0e-10)
                @test isapprox(
                    q64.finite_sample_mse,
                    q64.finite_sample_se^2 + (q64.finite_sample_mean_h2 - h2)^2;
                    atol = 1.0e-14
                )
            end
            # Large-MC cross-check (20_000 draws) against exact 1D quadrature
            q_mc = phenotyping_study_power(
                h2, S, n; design = des, h2_min = 0.15, clamp_h2 = true,
                n_mc = 20_000, rng = Xoshiro(810)
            )
            @test abs(q_mc.finite_sample_power - q_mc.mc_power) < 0.015
            @test abs(q_mc.finite_sample_mean_h2 - q_mc.mc_mean_h2) < 0.01
            @test abs(q_mc.finite_sample_se - q_mc.mc_se) < 0.01
        end

        # 2. Parent-offspring 1D quadrature over S_xx ~ (1/2) * Chisq(S - 1):
        #    < 1e-10 convergence vs 256-node ref and exact agreement with large MC!
        for (h2, S, n) in ((0.15, 10, 3), (0.5, 15, 4), (0.85, 12, 2))
            po64 = phenotyping_study_power(
                h2, S, n; design = :parent_offspring, clamp_h2 = true, n_quad = 64
            )
            po256 = phenotyping_study_power(
                h2, S, n; design = :parent_offspring, clamp_h2 = true, n_quad = 256
            )
            @test isapprox(po64.finite_sample_power, po256.finite_sample_power; atol = 1.0e-10)
            @test isapprox(po64.finite_sample_mean_h2, po256.finite_sample_mean_h2; atol = 1.0e-10)
            @test isapprox(po64.finite_sample_se, po256.finite_sample_se; atol = 1.0e-10)
            @test isapprox(po64.finite_sample_mse, po256.finite_sample_mse; atol = 1.0e-10)
            # Random S_xx strictly lowers unconditional power vs plug-in expected-S_xx when h2 > 0
            @test po64.finite_sample_power <= po64.power + 1.0e-12
        end

        # Cross-check parent-offspring (both h2_min = 0 and h2_min > 0, clamped and unclamped) vs MC
        po_mc = phenotyping_study_power(
            0.25, 12, 3; design = :parent_offspring, h2_min = 0.2, clamp_h2 = true,
            n_mc = 15_000, rng = Xoshiro(811)
        )
        @test abs(po_mc.finite_sample_power - po_mc.mc_power) < 0.02
        @test abs(po_mc.finite_sample_mean_h2 - po_mc.mc_mean_h2) < 0.01
        @test abs(po_mc.finite_sample_se - po_mc.mc_se) < 0.01

        po_uncl = phenotyping_study_power(
            0.35, 16, 4; design = :parent_offspring, clamp_h2 = false,
            n_mc = 15_000, rng = Xoshiro(812)
        )
        var_eps_ex = 0.5 * 0.35 * 0.65 + (1.0 - 0.5 * 0.35) / 4.0
        @test isapprox(po_uncl.finite_sample_mean_h2, 0.35; atol = 1.0e-14)
        @test isapprox(po_uncl.finite_sample_se, sqrt(2.0 * var_eps_ex / 13.0); atol = 1.0e-14)
        @test abs(po_uncl.finite_sample_power - po_uncl.mc_power) < 0.02
        @test abs(po_uncl.finite_sample_se - po_uncl.mc_se) < 0.015

        # Null h2 = 0 exact Type I error == alpha for parent-offspring quadrature too
        po_null = phenotyping_study_power(
            0.0, 12, 4; design = :parent_offspring, alpha = 0.05
        )
        @test isapprox(po_null.finite_sample_power, 0.05; atol = 1.0e-12)

        # Nested half-sib (d > 1) Lukacs-Beta 2D quadrature vs MC
        nest_mc = phenotyping_study_power(
            0.4, 18, 6; design = :half_sib, dams_per_sire = 3, clamp_h2 = true,
            n_mc = 15_000, rng = Xoshiro(813)
        )
        @test abs(nest_mc.finite_sample_power - nest_mc.mc_power) < 0.015
        @test abs(nest_mc.finite_sample_mean_h2 - nest_mc.mc_mean_h2) < 0.01
        @test abs(nest_mc.finite_sample_se - nest_mc.mc_se) < 0.01

        # method = :asymptotic & backward-compatible 14-arg PhenotypingPowerResult constructor
        p_asym = phenotyping_study_power(0.35, 30, 12; method = :asymptotic)
        @test isnan(p_asym.finite_sample_se) && isnan(p_asym.mc_se)
        p_leg = PhenotypingPowerResult(
            :half_sib, 0.3, 20, 10, 1, 200, 0.05, 0.8, 0.1, 0.196, 0, NaN, NaN, NaN
        )
        @test isnan(p_leg.finite_sample_mse)
    end
end
