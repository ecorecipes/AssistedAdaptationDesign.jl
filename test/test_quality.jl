using Aqua
using AssistedAdaptationDesign
using EffectivePopulationSize
using JET
using Test

@testset "Package Quality (Aqua, JET & Zero Export Clashes)" begin
    @testset "Zero export clashes with EffectivePopulationSize" begin
        aad_exports = Set(names(AssistedAdaptationDesign; all = false))
        eps_exports = Set(names(EffectivePopulationSize; all = false))
        delete!(aad_exports, :AssistedAdaptationDesign)
        delete!(eps_exports, :EffectivePopulationSize)
        @test isempty(intersect(aad_exports, eps_exports))
    end

    @testset "Plain-text ASCII show & error formatting" begin
        io = IOBuffer()
        Base.showerror(io, AdaptationDomainError(:h2, 1.5, "out of range"))
        @test occursin("AdaptationDomainError", String(take!(io)))
        Base.showerror(io, MissingAdaptationExtensionError(:phenotyping_study, :DecisionAnalysis))
        @test occursin("DecisionAnalysis", String(take!(io)))

        G = [0.4 -0.1; -0.1 0.3]
        P = [1.0 -0.05; -0.05 1.0]
        show(io, MIME("text/plain"), smith_hazel_index(G, P, [1.0, 0.0]))
        @test occursin("SelectionIndexResult", String(take!(io)))
        show(io, MIME("text/plain"), simulate_selection_response(SelectionProgramme(G, P; n_generations = 2)))
        @test occursin("SelectionTrajectory", String(take!(io)))
        show(io, MIME("text/plain"), LynchEpistasisModel(1.0, 0.1, 0.2, 0.1, 0.0, 0.0))
        @test occursin("LynchEpistasisModel", String(take!(io)))
        show(io, MIME("text/plain"), DMIModel(; K = 10.0, p_dmi = 0.05))
        @test occursin("DMIModel", String(take!(io)))
        agf = AssistedGeneFlowModel(; migration_rate = 0.05)
        show(io, MIME("text/plain"), critical_migration_bounds(agf))
        @test occursin("AGFMigrationBounds", String(take!(io)))
        show(io, MIME("text/plain"), optimal_broodstock_split(200.0, 20.0, (x, r) -> x))
        @test occursin("BroodstockSplitResult", String(take!(io)))
        show(io, MIME("text/plain"), phenotyping_study_power(0.3, 20, 10))
        @test occursin("PhenotypingPowerResult", String(take!(io)))
    end

    @testset "Aqua.jl" begin
        Aqua.test_all(AssistedAdaptationDesign)
    end

    @testset "JET.jl static analysis" begin
        JET.test_package(
            AssistedAdaptationDesign;
            target_modules = (AssistedAdaptationDesign,),
            toplevel_logger = nothing,
        )
    end
end
