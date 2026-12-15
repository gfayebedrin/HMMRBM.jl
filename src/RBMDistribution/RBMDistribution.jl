"""
    RBMEmission(rbm, hidden, l2)

The conditional distribution `P(v | h)` of the visible units of `rbm` when its hidden units
are clamped to the real-valued vector `h = hidden`. The visible units are then independent:

    log P(v | h) = vᵀ W h - E_v(v) - Σᵢ Γᵢ(θᵢ + (W h)ᵢ)

where `E_v` is the visible-layer energy (the field term) and `Γᵢ` the cumulant generating
function of visible unit `i`. In an HMM, `h` is the learned parameter of one state.

`l2` is the weight of the penalty `l2 * sum(abs2, h)` used when fitting `h`.

`rand(rng, dist)` samples with the global RNG and ignores `rng`, because
`RestrictedBoltzmannMachines.sample_v_from_h` takes no RNG argument.
"""
struct RBMEmission{H} <: Distribution
    rbm::RestrictedBoltzmannMachines.RBM
    hidden::H
    l2::Real
end

"""
    RBMEmissionFamily(rbm, l2)

The family of [`RBMEmission`](@ref) distributions of a fixed, pre-trained `rbm`,
parameterised by the hidden vector `h`. `l2` is the weight of the penalty on `h`.
"""
struct RBMEmissionFamily <: DistributionFamily{RBMEmission}
    rbm::RestrictedBoltzmannMachines.RBM
    l2::Real
end

hidden(dist::RBMEmission) = dist.hidden

rbm(dist::RBMEmission) = dist.rbm
rbm(dist::RBMEmissionFamily) = dist.rbm

l2(dist::RBMEmission) = dist.l2
l2(dist::RBMEmissionFamily) = dist.l2

family(dist::RBMEmission) = RBMEmissionFamily(dist.rbm, dist.l2)

parameter(dist::RBMEmission) = dist.hidden

Random.rand(dist::RBMEmission) = RestrictedBoltzmannMachines.sample_v_from_h(dist.rbm, dist.hidden)
Random.rand(::AbstractRNG, dist::RBMEmission) = Random.rand(dist)

DensityInterface.DensityKind(::RBMEmission) = DensityInterface.HasDensity()

function DensityInterface.logdensityof(dist::RBMEmission, obs::AbstractVector)
    log_P_v_given_h(rbm(dist), obs, hidden(dist))
end

function distribution(dist::RBMEmissionFamily, hidden)
    RBMEmission(dist.rbm, hidden, dist.l2)
end


"""
    baum_value_gradient(dist::RBMEmissionFamily, obs_seq, γⱼ)

Objective and gradient for fitting the hidden vector `h` of state `j` on one sequence:

    f(h) = Σₜ γⱼ[t] log P(vₜ | h) - l2 * sum(abs2, h)

Only `vᵀ W h` involves both `v` and `h`, and it is linear in `v`, so the sums over time
reduce to `Σₜ γⱼ[t] vₜ`, `Σₜ γⱼ[t] E_v(vₜ)` and `Σₜ γⱼ[t]`. These are
computed once, so each evaluation of `f` or `grad!` costs `O(n_visible * n_hidden)`
whatever the sequence length.
"""
function baum_value_gradient(dist::RBMEmissionFamily, obs_seq::AbstractVector, γⱼ::AbstractVector)

    # Visible units × time. For `eachcol(V)` this is `V` itself, with no copy.
    obs_mat = obs_seq isa Base.Slices ? Base.parent(obs_seq) : reduce(hcat, obs_seq)
    r = rbm(dist)
    Wᵀv̄ = r.w' * (obs_mat * γⱼ)
    Ē = γⱼ ⋅ vec(RestrictedBoltzmannMachines.energy(r.visible, obs_mat))
    Γ = sum(γⱼ)

    # Optim usually calls f and grad! at the same point, so the visible inputs W h are
    # cached and recomputed only when h changes.
    lasth = fill(convert(eltype(γⱼ), NaN), length(r.hidden))
    inputs = similar(γⱼ, length(r.visible))
    cumulants = similar(inputs)

    function calculate_common!(h::Vector)
        if h != lasth
            copy!(lasth, h)
            inputs .= RestrictedBoltzmannMachines.inputs_v_from_h(r, h)
        end
    end

    function f(h::Vector)
        calculate_common!(h)
        Wᵀv̄ ⋅ h - Ē - Γ * sum(cgfs!(cumulants, r.visible, inputs)) - l2(dist) * sum(abs2, h)
    end

    function grad!(∇ₕ::Vector, h::Vector)
        calculate_common!(h)
        mean_v = RestrictedBoltzmannMachines.mean_from_inputs(r.visible, inputs)
        ∇ₕ .= Wᵀv̄ .- Γ .* (r.w' * mean_v) .- 2 * l2(dist) .* h
    end

    return f, grad!
end

"""
    logdensityof(hmm::SingleSeqHMM)

Log-prior of the hidden vectors of an HMM with RBM emissions: `-l2 * Σⱼ sum(abs2, hⱼ)`,
with `l2 = hyperparameters(hmm).l2`. It is added to the log-likelihood reported by
`baum_welch`.

The hidden vectors are shared, but this term is counted once per sequence, matching the
penalty in the fitting objective, which is also summed over sequences.
"""
function DensityInterface.logdensityof(hmm::SingleSeqHMM{<:MultiSeqHMM{<:Any,<:RBMEmissionFamily,<:Any,<:Any,<:Any},<:Any})
    l2 = hyperparameters(hmm).l2
    norm2 = sum(sum(abs2, hidden(d)) for d in obs_distributions(hmm))
    return -l2 * norm2
end
