using AssistedAdaptationDesign
using EcologicalInterfaces: outcome, simulate
using EffectivePopulationSize: GeneticCovarianceSpec, gp_transfer_accuracy, lande_response
using LinearAlgebra: Symmetric, diag, dot, eigmin
using Tables: Tables
using Test

@testset "Multi-trait Selection, Bulmer Erosion, Smith-Hazel & G x E" begin
    @testset "Truncation intensity & exact Bulmer equilibrium" begin
        # p = 0.5: x_p = 0, i = sqrt(2/pi), k = 2/pi
        t50 = truncation_selection_intensity(0.5)
        @test isapprox(t50.threshold, 0.0; atol = 1.0e-14)
        @test isapprox(t50.intensity, sqrt(2.0 / pi); rtol = 1.0e-12)
        @test isapprox(t50.variance_reduction, 2.0 / pi; rtol = 1.0e-12)

        t10 = truncation_selection_intensity(0.1)
        @test isapprox(t10.intensity, 1.754983319324869; rtol = 1.0e-10)
        @test isapprox(t10.variance_reduction, t10.intensity * (t10.intensity - t10.threshold); rtol = 1.0e-14)

        # Bulmer equilibrium fixed-point check: va_eq = va0 - k * va_eq^2 / (va_eq + ve)
        eq = bulmer_equilibrium_variance(0.4, 0.6, t10.variance_reduction)
        @test isapprox(eq.va_eq, 0.4 - t10.variance_reduction * eq.va_eq^2 / (eq.va_eq + 0.6); atol = 1.0e-14)
        @test 0.0 < eq.va_eq < 0.4
        @test isapprox(eq.h2_eq, eq.va_eq / (eq.va_eq + 0.6); atol = 1.0e-14)

        # Boundary cases
        eq0 = bulmer_equilibrium_variance(0.4, 0.6, 0.0)
        @test isapprox(eq0.va_eq, 0.4; atol = 1.0e-14)
        eq_ve0 = bulmer_equilibrium_variance(1.0, 0.0, 0.8)
        @test isapprox(eq_ve0.va_eq, 1.0 / 1.8; atol = 1.0e-14)

        # Simulate 1D selection with Ne = Inf and verify convergence to exact Bulmer equilibrium!
        prog_1d = SelectionProgramme(
            reshape([0.4], 1, 1), reshape([1.0], 1, 1);
            truncation_fraction = 0.1, n_generations = 30, ne = Inf, bulmer = true,
        )
        tr_1d = simulate_selection_response(prog_1d)
        @test isapprox(tr_1d.G_series[end][1, 1], eq.va_eq; rtol = 1.0e-8)
        @test isapprox(tr_1d.heritability[end, 1], eq.h2_eq; rtol = 1.0e-8)
        # Generation 1 response equals exact breeder's equation R_1 = i * h^2_0 * sigma_P0
        @test isapprox(tr_1d.response[1, 1], t10.intensity * 0.4 * 1.0; rtol = 1.0e-12)
        # Generation 2 response is strictly smaller due to Bulmer variance erosion!
        @test tr_1d.response[2, 1] < tr_1d.response[1, 1]
        # Exact generation-2 Bulmer update: D_1 = -0.5 * k * h2_0 * V_A0
        d1_expected = -0.5 * t10.variance_reduction * 0.4 * 0.4
        @test isapprox(tr_1d.D_series[2][1, 1], d1_expected; atol = 1.0e-14)
        @test isapprox(tr_1d.G_series[2][1, 1], 0.4 + d1_expected; atol = 1.0e-14)
    end

    @testset "Selection intensity inversion & finite-Ne drift erosion" begin
        t20 = truncation_selection_intensity(0.2)
        prog_p = SelectionProgramme(
            reshape([0.35], 1, 1), reshape([1.0], 1, 1);
            truncation_fraction = 0.2, n_generations = 10, ne = 50.0, bulmer = true,
        )
        prog_i = SelectionProgramme(
            reshape([0.35], 1, 1), reshape([1.0], 1, 1);
            selection_intensity = t20.intensity, n_generations = 10, ne = 50.0, bulmer = true,
        )
        @test isapprox(prog_p.truncation_fraction, prog_i.truncation_fraction; rtol = 1.0e-10)
        @test isapprox(prog_p.variance_reduction_k, prog_i.variance_reduction_k; rtol = 1.0e-10)

        # Pure drift without Bulmer: G_t = (1 - 1/(2*Ne))^t * G_0 exactly!
        prog_drift = SelectionProgramme(
            reshape([0.5], 1, 1), reshape([1.0], 1, 1);
            truncation_fraction = 0.2, n_generations = 15, ne = 25.0, bulmer = false,
        )
        tr_drift = simulate_selection_response(prog_drift)
        for t in 0:15
            @test isapprox(tr_drift.G_series[t + 1][1, 1], 0.5 * (1.0 - 1.0 / 50.0)^t; rtol = 1.0e-12)
        end
    end

    @testset "Smith-Hazel & Kempthorne-Nordskog restricted selection index" begin
        # Thermal tolerance vs fecundity negative genetic correlation (-0.5)
        G = [0.4 -0.15; -0.15 0.3]
        P = [1.0 -0.1; -0.1 1.0]
        a = [1.0, 0.0]

        idx_uncon = smith_hazel_index(G, P, a)
        @test isapprox(idx_uncon.weights, P \ (G * a); rtol = 1.0e-13)
        # Unconstrained selection on thermal tolerance drags fecundity down!
        @test idx_uncon.expected_unit_response[1] > 0.0
        @test idx_uncon.expected_unit_response[2] < 0.0

        # Kempthorne-Nordskog restricted index holding fecundity response = 0
        idx_rest = smith_hazel_index(G, P, a; restricted_traits = [2])
        @test abs(idx_rest.expected_unit_response[2]) < 1.0e-13
        @test idx_rest.expected_unit_response[1] > 0.0
        # Restricted gain on target trait is strictly less than unconstrained (trade-off cost)
        @test idx_rest.expected_aggregate_gain < idx_uncon.expected_aggregate_gain
        @test 0.0 < idx_rest.accuracy < idx_uncon.accuracy

        # General constraint_matrix matches restricted_traits
        C = reshape([0.0, 1.0], 2, 1)
        idx_cmat = smith_hazel_index(G, P, a; constraint_matrix = C)
        @test isapprox(idx_cmat.weights, idx_rest.weights; atol = 1.0e-13)
    end

    @testset "Multivariate selection with pleiotropic load, G x E & GP transfer" begin
        G = [0.45 -0.18; -0.18 0.35]
        P = [1.0 -0.12; -0.12 1.0]
        prog_uncon = SelectionProgramme(
            G, P;
            trait_names = [:thermal_ctmax, :fecundity],
            economic_weights = [1.0, 0.0],
            truncation_fraction = 0.15,
            n_generations = 12,
            ne = 100.0,
            bulmer = true,
            r_G_wild = [0.65, 0.8],
            wild_h2_ratio = [0.6, 0.9],
        )
        tr_uncon = simulate_selection_response(prog_uncon)

        # Verify Falconer (1952) exact G x E identity on every generation
        for t in 1:12
            expected_w1 = gxe_correlated_response(tr_uncon.response[t, 1], 0.65, 1.0, 0.6)
            expected_w2 = gxe_correlated_response(tr_uncon.response[t, 2], 0.8, 1.0, 0.9)
            @test isapprox(tr_uncon.wild_response[t, 1], expected_w1; rtol = 1.0e-12)
            @test isapprox(tr_uncon.wild_response[t, 2], expected_w2; rtol = 1.0e-12)
        end
        @test tr_uncon.pleiotropic_load[end] > 0.0
        @test tr_uncon.mean_phenotype[end, 2] < 0.0

        # Restricted selection eliminates generation-1 correlated load on fecundity
        prog_rest = SelectionProgramme(
            G, P;
            trait_names = [:thermal_ctmax, :fecundity],
            economic_weights = [1.0, 0.0],
            restricted_traits = [2],
            truncation_fraction = 0.15,
            n_generations = 12,
            ne = 100.0,
            bulmer = true,
            r_G_wild = [0.65, 0.8],
            wild_h2_ratio = [0.6, 0.9],
        )
        tr_rest = simulate_selection_response(prog_rest)
        @test abs(tr_rest.response[1, 2]) < 1.0e-12
        @test tr_rest.pleiotropic_load[end] < tr_uncon.pleiotropic_load[end]

        # Genomic prediction transfer accuracy matches EffectivePopulationSize.gp_transfer_accuracy
        prog_gp0 = SelectionProgramme(
            G, P; index_weights = [1.0, 0.0], truncation_fraction = 0.2,
            n_generations = 5, genomic_accuracy = 0.75, fst_transfer = 0.0, bulmer = false,
        )
        prog_gp_fst = SelectionProgramme(
            G, P; index_weights = [1.0, 0.0], truncation_fraction = 0.2,
            n_generations = 5, genomic_accuracy = 0.75, fst_transfer = 0.12,
            gp_decay_rate = 2.5, bulmer = false,
        )
        tr_gp0 = simulate_selection_response(prog_gp0)
        tr_gp_fst = simulate_selection_response(prog_gp_fst)
        expected_ratio = gp_transfer_accuracy(0.75, 0.12; decay_rate = 2.5) / 0.75
        @test isapprox(tr_gp_fst.response[1, 1] / tr_gp0.response[1, 1], expected_ratio; rtol = 1.0e-12)

        # Interoperability with EffectivePopulationSize.GeneticCovarianceSpec & Tables.jl
        spec = GeneticCovarianceSpec(G, [1.0, 0.0]; P = P, trait_names = [:t1, :t2])
        prog_spec = SelectionProgramme(spec; truncation_fraction = 0.25, n_generations = 4)
        tr_spec = simulate(prog_spec)
        @test Tables.istable(typeof(tr_spec))
        @test length(Tables.rows(tr_spec)) == 5
        out = outcome(prog_spec, tr_spec)
        @test out.target_gain > 0.0

        # Direct differential mode matches Lande breeder's equation G * P^{-1} * S
        S_vec = [0.5, 0.1]
        prog_diff = SelectionProgramme(
            G, P; selection_differential = S_vec, n_generations = 3, bulmer = false,
        )
        tr_diff = simulate_selection_response(prog_diff)
        @test isapprox(vec(tr_diff.response[1, :]), lande_response(G, P \ S_vec); rtol = 1.0e-12)

        # Domain error checks
        @test_throws AdaptationDomainError truncation_selection_intensity(0.0)
        @test_throws AdaptationDomainError truncation_selection_intensity(1.0)
        @test_throws AdaptationDomainError SelectionProgramme([2.0;;], [1.0;;]) # P - G not PSD
        @test_throws AdaptationDomainError smith_hazel_index(G, P, [1.0, 0.0]; restricted_traits = [1, 2], constraint_matrix = [1.0 0.0; 0.0 1.0])
    end
end
