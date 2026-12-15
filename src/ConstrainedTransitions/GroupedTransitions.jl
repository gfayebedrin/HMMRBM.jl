"""
    struct GroupedTransitions{T, W<:AbstractArray{T,3}, B<:AbstractMatrix{T}} <: AbstractMatrix{T}

    GroupedTransitions(within, between)
    GroupedTransitions(::Type{<:AbstractArray}, ::Type{<:AbstractMatrix}, group_count, states_per_group)
    GroupedTransitions(::Type{<:Real}, group_count, states_per_group)
    GroupedTransitions(group_count, states_per_group)

A transition matrix over `P = group_count` groups of `K = states_per_group` states each.
State `i` belongs to group `(i - 1) ÷ K + 1`, so the groups are consecutive blocks.

- `within[g, :, :]` is the `K × K` block of transitions inside group `g`, with free entries.
- `between[g, h]` (for `g ≠ h`) is the probability of going from any state of group `g` to
  any given state of group `h`. Every entry of that off-diagonal block is equal.
  `between[g, g]` is not used.

This reduces the number of free transition parameters from `N²` to `P K² + P (P - 1)`.
The default constructors fill every entry with `1 / (P K)`, which is row-stochastic.
"""
struct GroupedTransitions{T,W<:AbstractArray{T,3},B<:AbstractMatrix{T}} <: AbstractMatrix{T}
    within::W             # P × K × K
    between::B            # P × P

    function GroupedTransitions(within::W, between::B) where {T,W<:AbstractArray{T,3},B<:AbstractMatrix{T}}
        P, K1, K2 = size(within)
        @assert K1 == K2 "Within blocks must be K×K"
        @assert size(between) == (P, P) "Between must be P×P"
        new{T,W,B}(within, between)
    end
end

# Constructors

function GroupedTransitions(
    W::Type{<:AbstractArray{T,3}},
    B::Type{<:AbstractMatrix{T}},
    group_count::Integer,
    states_per_group::Integer
) where {T}
    P = group_count
    K = states_per_group
    val = one(T) / (P * K)

    within = W(fill(val, P, K, K))
    between = B(fill(val, P, P))

    return GroupedTransitions(within, between)
end

function GroupedTransitions(
    T::Type{<:Real},
    group_count::Integer,
    states_per_group::Integer
)
    return GroupedTransitions(Array{T,3}, Matrix{T}, group_count, states_per_group)
end

function GroupedTransitions(
    group_count::Integer,
    states_per_group::Integer
)
    return GroupedTransitions(Float64, group_count, states_per_group)
end

"""
    group_count(A::GroupedTransitions)

Number of groups `P`.
"""
group_count(A::GroupedTransitions) = size(A.within, 1)

"""
    states_per_group(A::GroupedTransitions)

Number of states in each group `K`.
"""
states_per_group(A::GroupedTransitions) = size(A.within, 2)

"""
    state_count(A::GroupedTransitions)

Total number of states `P K`.
"""
state_count(A::GroupedTransitions) = size(A.within, 1) * size(A.within, 2)

Base.size(A::GroupedTransitions) = (state_count(A), state_count(A))
Base.eltype(::Type{GroupedTransitions{T}}) where {T} = T
Base.IndexStyle(::Type{<:GroupedTransitions}) = IndexCartesian()

# State index → (group, index within the group)
function _split_index(i::Int, K::Int)
    g = (i - 1) ÷ K + 1
    k = (i - 1) % K + 1
    return g, k
end

function Base.getindex(A::GroupedTransitions, i::Int, j::Int)
    K = states_per_group(A)
    gi, ki = _split_index(i, K)
    gj, kj = _split_index(j, K)
    if gi == gj
        return A.within[gi, ki, kj]
    else
        return A.between[gi, gj]
    end
end

# Broadcasting a unary function (such as `log`) keeps the grouped structure, so that
# `log.(trans)` has the same type as `trans` and can be updated in place by training.

Base.BroadcastStyle(::Type{<:GroupedTransitions}) = Base.Broadcast.ArrayStyle{GroupedTransitions}()

function _broadcast(f, A::GroupedTransitions)
    T = eltype(A)
    W = similar(A.within)
    B = similar(A.between)

    @inbounds for g in 1:size(A.within, 1), ki in 1:size(A.within, 2), kj in 1:size(A.within, 3)
        W[g, ki, kj] = f(A.within[g, ki, kj])
    end

    # between[g, g] is unused, so it is set to 0 instead of f(between[g, g]).
    @inbounds for g in 1:size(A.between, 1), h in 1:size(A.between, 2)
        B[g, h] = g == h ? zero(T) : f(A.between[g, h])
    end

    return GroupedTransitions(W, B)
end

Base.broadcast(f, A::GroupedTransitions) = _broadcast(f, A)

function Base.copy(bc::Base.Broadcast.Broadcasted{Base.Broadcast.ArrayStyle{GroupedTransitions}})
    @argcheck length(bc.args) == 1 "broadcast over GroupedTransitions only supports unary functions"
    arg = first(bc.args)
    A = arg isa GroupedTransitions ? arg :
        arg isa Base.Broadcast.Extruded ? arg.value :
        throw(ArgumentError("Unsupported broadcast argument type $(typeof(arg))"))
    return _broadcast(bc.f, A)
end

"""
    baum_welch_transition_update!(trans::GroupedTransitions, logtrans::GroupedTransitions, expected)

Maximum-likelihood update under the grouped constraint. With `ξ = expected`:

- The probability of staying in group `g` is the fraction of all transitions out of
  group `g` that stay in it, pooled over the states of `g`.
- Within group `g`, row `k` is that staying probability times the normalised counts
  `ξ[k, :]` inside the group.
- `between[g, h]` is the fraction of transitions out of group `g` that go to group `h`,
  divided by `K` because it is spread over the `K` states of `h`.

If state `k` of group `g` has no counts towards its own group, its within-group row is
set to `1 / K` instead of being scaled by the staying probability. That full row then
sums to more than 1 (by the probability of leaving group `g`). During `baum_welch` this
does not happen, because a small positive offset is added to every expected count.
"""
function baum_welch_transition_update!(trans::GroupedTransitions{T}, logtrans::GroupedTransitions, expected::AbstractMatrix) where {T}
    P = group_count(trans)
    K = states_per_group(trans)
    N = state_count(trans)

    expected_out = zeros(T, P)
    expected_in = zeros(T, P)
    expected_between = zeros(T, P, P)
    expected_within = zeros(T, P, K, K)

    @inbounds for i in 1:N
        groupᵢ, localᵢ = _split_index(i, K)
        for j in 1:N
            ξᵢⱼ = expected[i, j]
            groupⱼ, localⱼ = _split_index(j, K)
            expected_out[groupᵢ] += ξᵢⱼ
            if groupᵢ == groupⱼ
                expected_in[groupᵢ] += ξᵢⱼ
                expected_within[groupᵢ, localᵢ, localⱼ] += ξᵢⱼ
            else
                expected_between[groupᵢ, groupⱼ] += ξᵢⱼ
            end
        end
    end

    epsT = eps(T)

    @inbounds for g in 1:P
        group_persistence = expected_in[g] / (expected_out[g] + epsT)
        for ki in 1:K
            denom = sum(expected_within[g, ki, :])
            if denom == 0
                for kj in 1:K
                    trans.within[g, ki, kj] = 1 / K
                end
            else
                for kj in 1:K
                    trans.within[g, ki, kj] = group_persistence * (expected_within[g, ki, kj] / denom)
                end
            end
        end
    end

    @inbounds for g in 1:P, h in 1:P
        if g != h
            trans.between[g, h] = expected_between[g, h] / (K * (expected_out[g] + epsT))
        end
    end

    logtrans.within .= log.(trans.within)
    logtrans.between .= log.(trans.between)

    return nothing
end
