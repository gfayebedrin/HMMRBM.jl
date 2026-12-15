"""
    MultiSeqHMM(; inits, transitions, rbms, hiddens, l2=0.0, logits=nothing)

Build a `MultiSeqHMM` with RBM emissions from explicit parameters, with one RBM per
sequence.

- Without `logits`: `hiddens` is the `n_states × n_hidden` matrix of hidden vectors, and
  the emissions are [`RBMEmission`](@ref)s.
- With `logits` (`n_states × n_mix`): `hiddens` is `n_states × n_mix × n_hidden`, and the
  emissions are [`RBMMultiEmission`](@ref) mixtures.

`l2` is the weight of the penalty on the hidden vectors, stored in the emission families
and in `hyperparameters(hmm).l2`.
"""
function MultiSeqHMM(;
    inits,
    transitions,
    rbms::AbstractVector{<:RestrictedBoltzmannMachines.RBM},
    hiddens,
    l2::Real=0.0,
    logits::Union{Nothing,AbstractMatrix}=nothing,
)
    if logits === nothing
        @argcheck hiddens isa AbstractMatrix "hiddens must be a matrix when logits are not supplied"
        families = RBMEmissionFamily.(rbms, l2)
        return MultiSeqHMM(inits, transitions, families, hiddens, (; l2))
    else
        @argcheck hiddens isa AbstractArray{<:Any,3} "hiddens must be a 3D array when logits are supplied"
        @argcheck size(logits) == size(hiddens)[1:end-1] "logits and hiddens must agree on the number of states and mixture components"
        families = RBMMultiEmissionFamily.(rbms, l2)
        θ = stack_vector_matrix(logits, hiddens)
        return MultiSeqHMM(inits, transitions, families, θ, (; l2))
    end
end
