function baum_welch_has_converged(
    logL_evolution::Vector; atol::Real, loglikelihood_increasing::Bool
)
    if length(logL_evolution) >= 2
        logL, logL_prev = logL_evolution[end], logL_evolution[end-1]
        progress = logL - logL_prev
        if loglikelihood_increasing && progress < min(0, -atol)
            error("Loglikelihood decreased from $logL_prev to $logL in Baum-Welch")
        elseif progress < atol
            return true
        end
    end
    return false
end

function HiddenMarkovModels.baum_welch!(
    fb_storages::Vector{<:HiddenMarkovModels.ForwardBackwardStorage},
    logL_evolution::Vector,
    hmm::MultiSeqHMM,
    obs_sequences::AbstractVector{<:AbstractVector};
    atol::Real,
    max_iterations::Integer,
    loglikelihood_increasing::Bool,
    callback=(x -> nothing),
    optimizer=Optim.LBFGS(),
    options=Optim.Options(),
)
    controls = [fill(nothing, length(obs_sequences[s])) for s in eachindex(obs_sequences)]
    seq_ends = [(length(obs_sequences[s]),) for s in eachindex(obs_sequences)]
    for iteration in 1:max_iterations
        callback((; iteration, logL_evolution))

        Threads.@threads for (storage, subhmm, obs_seq, ctrl, ends) in zip(fb_storages, adapt(Array, hmm), obs_sequences, controls, seq_ends) |> collect
            HiddenMarkovModels.forward_backward!(storage, subhmm, obs_seq, ctrl; seq_ends=ends)
        end

        push!(logL_evolution, logdensityof(hmm) + sum(sum(fs.logL) for fs in fb_storages))
        fit!(hmm, fb_storages, obs_sequences; optimizer, options)
        if baum_welch_has_converged(logL_evolution; atol, loglikelihood_increasing)
            break
        end
    end
    return nothing
end

"""
    baum_welch(hmm_guess, obs_sequences; atol, max_iterations, loglikelihood_increasing, callback, optimizer, options)

Fit a `MultiSeqHMM` with the Baum-Welch (EM) algorithm, starting from a copy of `hmm_guess`.

`obs_sequences[s]` is the observation sequence of sequence `s` (a vector of observations,
for example `eachcol(V)` for a matrix `V` of size visible units × time steps).

Each iteration runs forward-backward on every sequence, then updates the initial
distributions and transition matrices of each sequence, and the shared emission
parameters of each state (by numerical optimisation with `Optim`).

Returns `(hmm_est, logL_evolution)`. `logL_evolution[i]` is the objective at the start of
iteration `i`: the log-likelihood of all sequences plus the log-prior of the model (for
RBM emissions, minus the `l2` penalty, see `logdensityof(::SingleSeqHMM)`).

# Keyword arguments

- `atol=1e-5`: stop when the objective increases by less than `atol` in one iteration.
- `max_iterations=100`: maximum number of iterations.
- `loglikelihood_increasing=true`: throw an error if the objective decreases by more than
  `atol`. The emission step is a numerical optimisation, so a small decrease is possible.
- `callback`: called as `callback((; iteration, logL_evolution))` at the start of each
  iteration.
- `optimizer=Optim.LBFGS()`, `options=Optim.Options()`: passed to `Optim.optimize` for the
  emission parameters of each state.
"""
function HiddenMarkovModels.baum_welch(
    hmm_guess::MultiSeqHMM,
    obs_sequences::AbstractVector{<:AbstractVector};
    atol=1e-5,
    max_iterations=100,
    loglikelihood_increasing=true,
    callback=(x -> nothing),
    optimizer=Optim.LBFGS(),
    options=Optim.Options(),
)
    hmm = deepcopy(hmm_guess)

    fb_storages = [
        HiddenMarkovModels.initialize_forward_backward(
            hmm[s],
            obs_sequences[s],
            fill(nothing, length(obs_sequences[s]));
            seq_ends=(length(obs_sequences[s]),),
        )
        for s in eachindex(obs_sequences)
    ]
    logL_evolution = eltype(fb_storages).parameters[1][]
    sizehint!(logL_evolution, max_iterations)
    HiddenMarkovModels.baum_welch!(
        fb_storages,
        logL_evolution,
        hmm,
        obs_sequences;
        atol,
        max_iterations,
        loglikelihood_increasing,
        callback,
        optimizer,
        options,
    )
    return hmm, logL_evolution
end


"""
    baum_welch_transition_update!(trans, logtrans, expected)

M-step for one transition matrix. `expected[i, j]` is the expected number of transitions
from state `i` to state `j` (summed over time). Writes the new transition matrix into
`trans` and its elementwise log into `logtrans`.

The generic method normalises each row of `expected`. Constrained transition types
(`GroupedTransitions`, `SparseTransitions`, `AnnealedTransitions`) add methods with their
own update rule.
"""
function baum_welch_transition_update!(trans::T, logtrans::LT, expected::AbstractMatrix) where {T<:AbstractMatrix, LT<:AbstractMatrix}
    @argcheck size(trans) == size(expected) DimensionMismatch
    @argcheck hasmethod(setindex!, (T, eltype(trans), Int, Int)) TypeError
    @argcheck hasmethod(setindex!, (LT, eltype(logtrans), Int, Int)) TypeError
    trans .= expected
    foreach(sum_to_one!, eachrow(trans))
    logtrans .= log.(trans)
    return nothing
end


function StatsAPI.fit!(
    hmm::MultiSeqHMM,
    fb_storages::Vector{<:HiddenMarkovModels.ForwardBackwardStorage},
    obs_sequences::AbstractVector{<:AbstractVector};
    optimizer=Optim.LBFGS(),
    options=Optim.Options(),
)
    γs = getproperty.(fb_storages, :γ)
    ξs = getproperty.(fb_storages, :ξ)


    # Fit inits
    Threads.@threads for (γ, init, loginit) in zip(γs, inits(hmm), loginits(hmm)) |> collect
        sum!(init, γ)
        sum_to_one!(init)
        loginit .= log.(init)
    end

    # Fit transitions
    Threads.@threads for (ξ, trans, logtrans) in zip(ξs, transitions(hmm), logtransitions(hmm)) |> collect
        # ξ[end] is always zero (no transition after the last time step), so reuse it to
        # hold the summed counts.
        scratch = ξ[end]
        fill!(scratch, zero(eltype(scratch)))
        for t in 1:(length(ξ)-1)
            scratch .+= ξ[t]
        end
        # The small offset keeps every transition probability positive, so that the log
        # stays finite and an unvisited state does not produce a zero row.
        baum_welch_transition_update!(trans, logtrans, scratch .+ 1e-9)
    end

    # Fit the emission parameters, one state at a time. Each state's parameter is shared
    # by all sequences. :dynamic because the optimisation time varies between states.
    Threads.@threads :dynamic for j in 1:state_count(hmm)
        fit!(
            distribution.(emissions(hmm), Ref(selectdim(emission_parameters(hmm), 1, j))),
            obs_sequences,
            view.(γs, j, :);
            optimizer,
            options,
        )
    end


    # Warn about the first problem found in each sequence before the check below throws.
    for (init, dists, trans) in zip(initialization.(hmm), obs_distributions.(hmm), transition_matrix.(hmm))
        if !(length(init) == length(dists) == size(trans, 1) == size(trans, 2))
            @warn "length(init) = $(length(init)), length(dists) = $(length(dists))), size(trans) = $(size(trans))"
        elseif !HiddenMarkovModels.valid_prob_vec(init)
            @warn "Invalid initial probabilities: $(init)"
        elseif !HiddenMarkovModels.valid_trans_mat(trans)
            @warn "Invalid transition matrix: $(trans)" 
        elseif !HiddenMarkovModels.valid_dists(dists)
            @warn "Invalid distributions: $(dists)"
        end
    end

    @argcheck HiddenMarkovModels.valid_hmm(hmm)

    return nothing
end


function StatsAPI.fit!(
    dists::AbstractVector,
    obs_sequences::AbstractVector{<:AbstractVector},
    γsⱼ::AbstractVector{<:AbstractVector};
    optimizer=Optim.LBFGS(),
    options=Optim.Options(),
)
    @argcheck length(dists) == length(obs_sequences) == length(γsⱼ) DimensionMismatch

    u_p = unique(parameter.(dists))
    @argcheck length(u_p) == 1 ArgumentError("All distributions must share the same parameter object")

    θ_param = only(u_p)
    θ0 = copy(θ_param)
    ∇ = similar(θ0)
    ∇_tmp = similar(θ0)

    # θ is shared, so its objective is the sum over sequences. Optim minimises, hence the
    # minus signs.
    baum_objs_grads = baum_value_gradient.(dists, obs_sequences, γsⱼ)

    function f(θ)
        -sum(baum_objs_grads[i][1](θ) for i in eachindex(baum_objs_grads))
    end

    function grad!(∇, θ)
        fill!(∇, zero(eltype(∇)))
        for i in eachindex(baum_objs_grads)
            baum_objs_grads[i][2](∇_tmp, θ)
            ∇ .-= ∇_tmp
        end
    end

    res = Optim.optimize(f, grad!, θ0, optimizer, options)

    θ_param .= Optim.minimizer(res)

    return nothing
end
