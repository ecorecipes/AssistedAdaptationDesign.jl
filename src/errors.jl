# Typed exception hierarchy and domain-validation helpers for AssistedAdaptationDesign.jl.

"""
    AssistedAdaptationError <: Exception

Abstract supertype for domain and extension errors thrown by `AssistedAdaptationDesign.jl`.
"""
abstract type AssistedAdaptationError <: Exception end

"""
    AdaptationDomainError(field::Symbol, value, reason::AbstractString) <: AssistedAdaptationError

Thrown when a quantitative-genetic, breeding, hybridisation, assisted-gene-flow, or
heritability-estimation argument violates its mathematical or biological domain.
"""
struct AdaptationDomainError <: AssistedAdaptationError
    field::Symbol
    value::Any
    reason::String
    function AdaptationDomainError(field::Symbol, value, reason::AbstractString)
        return new(field, value, String(reason))
    end
end

function Base.showerror(io::IO, e::AdaptationDomainError)
    print(
        io, "AdaptationDomainError on `", e.field, "` (got ", repr(e.value), "): ",
        e.reason,
    )
    return nothing
end

"""
    MissingAdaptationExtensionError(func::Symbol, dep::Symbol) <: AssistedAdaptationError

Thrown when calling an optional ecosystem integration entry point (`func`) whose
weak-dependency extension (`dep`) has not yet been loaded with `using`.
"""
struct MissingAdaptationExtensionError <: AssistedAdaptationError
    func::Symbol
    dep::Symbol
end

function Base.showerror(io::IO, e::MissingAdaptationExtensionError)
    print(
        io, "MissingAdaptationExtensionError: `", e.func, "` requires loading `",
        e.dep, "` (`using ", e.dep, "`).",
    )
    return nothing
end

# ==============================================================================
# Scalar and Matrix Validation Helpers
# ==============================================================================

function _check_finite(x::Real, field::Symbol)::Float64
    xf = Float64(x)
    isfinite(xf) || throw(AdaptationDomainError(field, x, "must be finite"))
    return xf
end

function _check_positive(x::Real, field::Symbol)::Float64
    xf = Float64(x)
    (isfinite(xf) && xf > 0.0) ||
        throw(AdaptationDomainError(field, x, "must be finite and > 0"))
    return xf
end

function _check_positive_or_inf(x::Real, field::Symbol)::Float64
    xf = Float64(x)
    (!isnan(xf) && xf > 0.0) ||
        throw(AdaptationDomainError(field, x, "must be > 0 (finite or Inf)"))
    return xf
end

function _check_nonnegative(x::Real, field::Symbol)::Float64
    xf = Float64(x)
    (isfinite(xf) && xf >= 0.0) ||
        throw(AdaptationDomainError(field, x, "must be finite and >= 0"))
    return xf
end

function _check_probability(x::Real, field::Symbol)::Float64
    xf = Float64(x)
    (isfinite(xf) && 0.0 <= xf <= 1.0) ||
        throw(AdaptationDomainError(field, x, "must lie in [0, 1]"))
    return xf
end

function _check_unit_open(x::Real, field::Symbol)::Float64
    xf = Float64(x)
    (isfinite(xf) && 0.0 < xf < 1.0) ||
        throw(AdaptationDomainError(field, x, "must lie strictly in (0, 1)"))
    return xf
end

function _check_correlation(x::Real, field::Symbol)::Float64
    xf = Float64(x)
    (isfinite(xf) && -1.0 <= xf <= 1.0) ||
        throw(AdaptationDomainError(field, x, "must lie in [-1, 1]"))
    return xf
end

function _check_conf_level(x::Real, field::Symbol = :conf_level)::Float64
    xf = Float64(x)
    (isfinite(xf) && 0.0 < xf < 1.0) ||
        throw(AdaptationDomainError(field, x, "confidence level must lie in (0, 1)"))
    return xf
end

function _check_ploidy(ploidy::Integer)::Int
    p = Int(ploidy)
    p >= 1 || throw(AdaptationDomainError(:ploidy, ploidy, "must be an integer >= 1"))
    return p
end

function _symmetrize(M::Matrix{Float64})::Matrix{Float64}
    return Matrix{Float64}(0.5 .* (M .+ transpose(M)))
end

function _validate_psd_matrix(
        M::AbstractMatrix{<:Real}, field::Symbol;
        sym_tol::Float64 = 1.0e-8, eig_tol::Float64 = 1.0e-9,
    )::Matrix{Float64}
    n, m = size(M)
    (n >= 1 && n == m) ||
        throw(DimensionMismatch("$field must be a non-empty square matrix, got ($n, $m)"))
    A = Matrix{Float64}(M)
    all(isfinite, A) ||
        throw(AdaptationDomainError(field, M, "matrix entries must be finite"))
    asym = maximum(abs.(A .- transpose(A)))
    asym <= sym_tol || throw(
        AdaptationDomainError(
            field, asym,
            "matrix must be symmetric (max asymmetry = $asym > $sym_tol)",
        ),
    )
    S = Symmetric(0.5 .* (A .+ transpose(A)))
    lam_min = eigmin(S)
    lam_min >= -eig_tol || throw(
        AdaptationDomainError(
            field, lam_min,
            "matrix must be positive semidefinite (min eigenvalue = $lam_min < -$eig_tol)",
        ),
    )
    return Matrix{Float64}(S)
end

function _validate_spd_matrix(
        M::AbstractMatrix{<:Real}, field::Symbol;
        sym_tol::Float64 = 1.0e-8, eig_tol::Float64 = 1.0e-12,
    )::Matrix{Float64}
    A = _validate_psd_matrix(M, field; sym_tol, eig_tol = 0.0)
    lam_min = eigmin(Symmetric(A))
    lam_min > eig_tol || throw(
        AdaptationDomainError(
            field, lam_min,
            "matrix must be strictly positive definite (min eigenvalue = $lam_min <= $eig_tol)",
        ),
    )
    return A
end
