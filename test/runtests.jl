using Test

@testset "AssistedAdaptationDesign.jl" begin
    include("test_selection_design.jl")
    include("test_outbreeding.jl")
    include("test_gene_flow.jl")
    include("test_heritability_studies.jl")
    include("test_extensions.jl")
    include("test_p2_gaps.jl")
    include("test_quality.jl")
end
