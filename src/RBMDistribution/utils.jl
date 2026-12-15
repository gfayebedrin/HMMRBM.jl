σ(z) = logistic(z)
σ_prime(z) = σ(z) * (one(z) - σ(z))


"""
    log1pexp_fast(x)

`log(1 + exp(x))`, written to be cheap inside broadcasts (`@inline`, `@fastmath`). Beyond `|x| > 20` the result is `x` or `exp(x)` to within floating-point
precision, which also avoids overflow of `exp`.
"""
@inline @fastmath function log1pexp_fast(x::T) where {T<:Real}
    if x > T(20)
        return x
    elseif x < T(-20)
        return exp(x)
    else
        return log1p(exp(x))
    end
end


"""
    my_mult(A, B)

Contract matrix `A` with array `B` over the second dimension of `A` and the first
dimension of `B`. This is `A * B` extended to arrays `B` with more than two dimensions; the
result has size `(size(A, 1), size(B)[2:end]...)`.
"""
my_mult(A::AbstractMatrix, B::AbstractVector) = A * B
my_mult(A::AbstractMatrix, B::AbstractMatrix) = A * B
function my_mult(A::AbstractMatrix, B::AbstractArray{T, N}) where {T, N}
    @argcheck size(A, 2) == size(B, 1) DimensionMismatch(
        "Incompatible dimensions: size(A) = $(size(A)), size(B) = $(size(B))"
    )

    tail_dims = Base.tail(size(B))
    result_eltype = promote_type(eltype(A), T)
    out = similar(B, result_eltype, (size(A, 1), tail_dims...))

    @views begin
        flat_B = reshape(B, size(B, 1), :)
        flat_out = reshape(out, size(out, 1), :)
        mul!(flat_out, A, flat_B)
    end

    out
end


"""
    stack_vector_matrix(v, mat)

Concatenate `v` and `mat` along the last dimension of `mat`, with `v` first. If `mat` has
size `(K..., M)`, `v` must have size `K` and the result has size `(K..., M + 1)`. For a
vector `v` and a matrix `mat`, `v` becomes the first column. Inverse of
[`unstack_vector_matrix`](@ref).
"""
function stack_vector_matrix(v::AbstractArray{T, N}, mat::AbstractArray{T, Np1}) where {T,N,Np1}
    (K..., M) = size(mat)
    @argcheck size(v) == K DimensionMismatch("Vector size must match matrix size except for last dimension")
    @argcheck Np1 == N + 1 DimensionMismatch("Matrix must have one more dimension than vector")

    θ = similar(mat, K..., M+1)
    selectdim(θ, ndims(θ), 1) .= v
    selectdim(θ, ndims(θ), 2:M+1) .= mat

    θ
end

"""
    unstack_vector_matrix(θ)

Split `θ` along its last dimension into the first slice and the rest, returned as views
`(v, mat)`. Inverse of [`stack_vector_matrix`](@ref).
"""
function unstack_vector_matrix(θ::AbstractArray{T, N}) where {T,N}
    M_plus_1 = size(θ, N)

    v = selectdim(θ, ndims(θ), 1)
    mat = selectdim(θ, ndims(θ), 2:M_plus_1)

    v, mat
end
