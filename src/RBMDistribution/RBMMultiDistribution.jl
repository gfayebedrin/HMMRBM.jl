"""
    RBMMultiEmission(rbm, θ, l2)
    RBMMultiEmission(rbm, hiddens, logits, l2)

A mixture of [`RBMEmission`](@ref) distributions of the same `rbm`:

    P(v) = Σₖ aₖ P(v | hₖ),   a = softmax(logits)

`θ` is an `n_mix × (n_hidden + 1)` matrix: column 1 holds the `logits`, columns
`2:end` hold the hidden vectors, one per row (`hiddens` is `n_mix × n_hidden`).
Keeping both in one array lets the optimiser fit them together.

`l2` is the weight of the penalty `l2 * sum(abs2, hiddens)`. The logits are not penalised.

`rand(rng, dist)` draws the component with `rng`, but samples the visible units with the
global RNG, as for [`RBMEmission`](@ref).
"""
struct RBMMultiEmission{Θ} <: Distribution
    rbm::RestrictedBoltzmannMachines.RBM
    θ::Θ
    l2::Real
end

"""
    RBMMultiEmissionFamily(rbm, l2)

The family of [`RBMMultiEmission`](@ref) distributions of a fixed, pre-trained `rbm`,
parameterised by the stacked array `θ`. In a `MultiSeqHMM` the shared parameter is then
an `n_states × n_mix × (n_hidden + 1)` array.
"""
struct RBMMultiEmissionFamily <: DistributionFamily{RBMMultiEmission}
    rbm::RestrictedBoltzmannMachines.RBM
    l2::Real
end

function RBMMultiEmission(rbm::RestrictedBoltzmannMachines.RBM, hiddens::AbstractArray, logits::AbstractArray, l2::Real)
    RBMMultiEmission(rbm, stack_vector_matrix(logits, hiddens), l2)
end

θ(dist::RBMMultiEmission) = dist.θ

rbm(dist::RBMMultiEmission) = dist.rbm
rbm(dist::RBMMultiEmissionFamily) = dist.rbm

l2(dist::RBMMultiEmission) = dist.l2
l2(dist::RBMMultiEmissionFamily) = dist.l2

logits(dist::RBMMultiEmission) = first(unstack_vector_matrix(θ(dist)))
hiddens(dist::RBMMultiEmission) = last(unstack_vector_matrix(θ(dist)))

family(dist::RBMMultiEmission{Θ}) where {Θ} = RBMMultiEmissionFamily(dist.rbm, dist.l2)

parameter(dist::RBMMultiEmission) = θ(dist)

function Random.rand(rng::AbstractRNG, dist::RBMMultiEmission)
    aₖ = softmax(logits(dist))
    k = rand(rng, Categorical(aₖ))
    RestrictedBoltzmannMachines.sample_v_from_h(rbm(dist), selectdim(hiddens(dist), 1, k))
end
Random.rand(dist::RBMMultiEmission) = Random.rand(Random.default_rng(), dist)

DensityInterface.DensityKind(::RBMMultiEmission) = DensityInterface.HasDensity()

function DensityInterface.logdensityof(dist::RBMMultiEmission, obs::AbstractVector)
    log_aₖ = logits(dist) .- logsumexp(logits(dist))
    # log P(v | hₖ) = F(hₖ) - E(v, hₖ), with F(h) = -log Σᵥ exp(-E(v, h))
    E = RestrictedBoltzmannMachines.energy(rbm(dist), obs, hiddens(dist)')
    F = RestrictedBoltzmannMachines.free_energy_h(rbm(dist), hiddens(dist)')
    logsumexp(log_aₖ + F - E)
end

function distribution(dist::RBMMultiEmissionFamily, θ)
    RBMMultiEmission(rbm(dist), θ, l2(dist))
end

# Quantities that depend only on θ, shared by f and grad! in `baum_value_gradient`. The
# sizes are only known at the first call (the number of components comes from length(θ)),
# so the arrays start empty.
mutable struct BaumCache{T}
    lastθ::Vector{T}
    log_aₖ::Vector{T}
    hiddens::Matrix{T}
    log_prob_component::Matrix{T}
    log_prob_state::Vector{T}
    is_initialized::Bool
end

function BaumCache(::Type{T}) where {T}
    return BaumCache{T}(
        T[],
        T[],
        Matrix{T}(undef, 0, 0),
        Matrix{T}(undef, 0, 0),
        T[],
        false,
    )
end

function baum_value_gradient(dist::RBMMultiEmissionFamily, obs_seq::AbstractVector, γⱼ::AbstractVector)

    # γⱼ: Vector indexed by t (time)
    obs_mat = obs_seq isa Base.Slices ? Base.parent(obs_seq) : reduce(hcat, obs_seq)
    o = obs_mat' # Matrix indexed by t (time), i (visible units)
    W = rbm(dist).w # Matrix indexed by i (visible units), μ (hidden units)
    oW = o * W # Matrix indexed by t (time), μ (hidden units)
    Eₒ = RestrictedBoltzmannMachines.energy(rbm(dist).visible, o') # Vector indexed by t (time)

    n_hidden = size(W, 2)
    n_time = length(obs_seq)

    function initialize!(cache::BaumCache{T}; n_time, n_hidden, n_mix) where {T}
        cache.lastθ = Vector{T}(undef, (n_hidden + 1) * n_mix)
        cache.log_aₖ = Vector{T}(undef, n_mix)
        cache.hiddens = Matrix{T}(undef, n_mix, n_hidden)
        cache.log_prob_component = Matrix{T}(undef, n_time, n_mix)
        cache.log_prob_state = Vector{T}(undef, n_time)
        cache.is_initialized = true
    end

    cache = BaumCache(eltype(γⱼ))

    function calculate_common!(θ::Vector)
        if !cache.is_initialized
            n_mix = length(θ) ÷ (n_hidden + 1)
            initialize!(cache; n_time, n_hidden, n_mix)
        end

        if θ != cache.lastθ
            copy!(cache.lastθ, θ)
            logits, hiddens = unstack_vector_matrix(reshape(θ, :, n_hidden + 1))
            cache.log_aₖ .= logits .- logsumexp(logits)
            cache.hiddens .= hiddens
            cache.log_prob_component .= log_P_v_given_h(rbm(dist), Eₒ, oW', hiddens')
            cache.log_prob_state .= logsumexp(cache.log_aₖ' .+ cache.log_prob_component; dims=2)
        end
    end

    # f(θ) = Σₜ γⱼ[t] log Σₖ aₖ P(vₜ | hₖ) - l2 * sum(abs2, hiddens)
    function f(θ::Vector)
        calculate_common!(θ)
        γⱼ ⋅ cache.log_prob_state - l2(dist) * sum(abs2, cache.hiddens)
    end

    function grad!(∇::Vector, θ::Vector)
        calculate_common!(θ)

        # Posterior probability of component k at time t
        posterior = similar(cache.log_prob_component) # Matrix indexed by t (time), k (mixture components)
        @. posterior = exp(cache.log_aₖ' + cache.log_prob_component - cache.log_prob_state)

        γpost = γⱼ .* posterior # Matrix indexed by t (time), k (mixture components)
        weight = vec(sum(γpost, dims=1)) # Vector indexed by k (mixture components)

        # Derivative with respect to logit k: Σₜ γⱼ[t] (posterior[t, k] - aₖ)
        grad_logits = weight .- sum(γⱼ) .* exp.(cache.log_aₖ)

        Wᵀσ = W' * RestrictedBoltzmannMachines.mean_v_from_h(rbm(dist), cache.hiddens') # Matrix indexed by μ (hidden units), k (mixture components)

        # Derivative with respect to hₖ: Σₜ γⱼ[t] posterior[t, k] (Wᵀvₜ - Wᵀ E[v | hₖ]) - 2 l2 hₖ
        grad_hiddens = γpost' * oW .- weight .* Wᵀσ' .- 2 * l2(dist) * cache.hiddens

        ∇ .= stack_vector_matrix(grad_logits, grad_hiddens)[:]
    end

    return f, grad!
end


"""
    logdensityof(hmm::SingleSeqHMM)

Log-prior of the hidden vectors of an HMM with mixture RBM emissions:
`-l2 * Σⱼ sum(abs2, hiddensⱼ)`, with `l2 = hyperparameters(hmm).l2`. As for
[`RBMEmission`](@ref), it is counted once per sequence.
"""
function DensityInterface.logdensityof(hmm::SingleSeqHMM{<:MultiSeqHMM{<:Any,<:RBMMultiEmissionFamily,<:Any,<:Any,<:Any},<:Any})
    l2 = hyperparameters(hmm).l2
    norm2 = sum(sum(abs2, hiddens(d)) for d in obs_distributions(hmm))
    return -l2 * norm2
end
