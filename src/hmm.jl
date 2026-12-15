"""
    hmm_rbm(rbms, n_states; l2=0.0)

Build a starting `MultiSeqHMM` with `n_states` states for one observed sequence per RBM in
`rbms`. All RBMs must have the same hidden layer size, because the hidden vector of each
state is shared by all sequences.

- Initial distributions are uniform.
- Each transition matrix is close to uniform with an extra weight of 1 on the diagonal
  (so a self-transition has probability about `2 / (n_states + 1)`). Small random noise
  breaks the symmetry between states, so the global RNG is used.
- The emission parameters are an `n_states × size(rbm.hidden)...` array of zeros: every
  state starts from the hidden vector `h = 0`.
- `l2` is the weight of the penalty `l2 * sum(abs2, h)` on the hidden vectors. It is stored
  in the emission families and in `hyperparameters(hmm).l2`.
"""
function hmm_rbm(rbms::AbstractVector{<:RestrictedBoltzmannMachines.RBM}, n_states::Integer; l2::Real=0.0)

    @argcheck !isempty(rbms) ArgumentError("At least one RBM is required")

    _size_hidden = unique(size.(getfield.(rbms, :hidden)))
    @argcheck length(_size_hidden) == 1 ArgumentError("All RBMs must have the same hidden layer size")
    size_hidden = only(_size_hidden)

    init = fill(1 / n_states, n_states)
    inits = [copy(init) for _ in rbms]

    function random_transition()
        trans = abs.(1 .+ 0.01 .* randn(n_states, n_states)) + I
        foreach(sum_to_one!, eachrow(trans))
        trans
    end
    transitions = [random_transition() for _ in rbms]

    emissions = RBMEmissionFamily.(rbms, l2)

    θ = zeros(eltype(init), n_states, size_hidden...)

    return MultiSeqHMM(inits, transitions, emissions, θ, (; l2))
end
