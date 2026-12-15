"""
    cgfs!(out, x, y)
    cgfs!(out, visible, inputs)
    cgfs!(out, rbm, h)

Write into `out` the cumulant generating function `Γᵢ` of each unit of a layer at the given
inputs, that is the log normalisation constant of unit `i` given its input. With a layer and
`inputs`, the layer's own fields are added to the inputs. With an RBM and `h`, the inputs
are `W h` and the layer is the visible layer.

Binary layers have a faster method that uses `log1pexp_fast`.
"""
function cgfs!(out::AbstractArray, x, y)
    out .= RestrictedBoltzmannMachines.cgfs(x, y)
    return out
end

function cgfs!(out::AbstractArray, visible::RestrictedBoltzmannMachines.Binary, inputs::AbstractArray)
    @. out = log1pexp_fast(inputs + visible.θ)
    return out
end

function cgfs!(out::AbstractArray, rbm::RestrictedBoltzmannMachines.RBM, h::AbstractArray)
    inputs = RestrictedBoltzmannMachines.inputs_v_from_h(rbm, h)
    cgfs!(out, rbm.visible, inputs)
end


"""
    log_P_v_given_h(rbm, v, h)
    log_P_v_given_h(rbm, Eᵥ, Wᵀv, h)

`log P(v | h)` for an RBM with hidden units clamped to `h`, see [`RBMEmission`](@ref).

`v` can hold one visible vector or several as columns, and `h` one hidden vector or
several as columns. The result is indexed by (column of `v`, column of `h`) and is a
scalar when both are vectors.

The second form takes the parts that depend only on `v`, for use when `v` is fixed and
`h` varies: `Eᵥ = energy(rbm.visible, v)` and `Wᵀv = rbm.w' * v`.
"""
function log_P_v_given_h(rbm::RestrictedBoltzmannMachines.RBM, Eᵥ::Union{AbstractArray,Real}, Wᵀv::AbstractArray, h::AbstractArray)
    interaction = my_mult(Wᵀv', h)
    cumulants = similar(Wᵀv, (length(rbm.visible), Base.tail(size(h))...))
    cgfs!(cumulants, rbm, h)
    cumulant = sum(cumulants; dims=1)
    length(cumulant) == 1 && (cumulant = only(cumulant))
    @. return interaction - Eᵥ - cumulant
end

function log_P_v_given_h(rbm::RestrictedBoltzmannMachines.RBM, v::AbstractArray, h::AbstractArray)
    Eᵥ = RestrictedBoltzmannMachines.energy(rbm.visible, v)
    Wᵀv = rbm.w' * v
    log_P_v_given_h(rbm, Eᵥ, Wᵀv, h)
end


"""
    log_P_v_given_h!(out, rbm, Eᵥ, Wᵀv, h)

In-place version of [`log_P_v_given_h`](@ref).
"""
function log_P_v_given_h!(out::AbstractArray, rbm::RestrictedBoltzmannMachines.RBM, Eᵥ::Union{AbstractArray,Real}, Wᵀv::AbstractArray, h::AbstractArray)
    interaction = my_mult(Wᵀv', h)
    cumulants = similar(Wᵀv, (length(rbm.visible), Base.tail(size(h))...))
    cgfs!(cumulants, rbm, h)
    cumulant = sum(cumulants; dims=1)
    @. out = interaction - Eᵥ - cumulant
    return out
end


"""
    ∂ₕlog_P_v_given_h(rbm, Wᵀv, h)

Gradient of `log P(v | h)` with respect to `h`: `Wᵀv - Wᵀ E[v | h]`, with
`Wᵀv = rbm.w' * v`.
"""
function ∂ₕlog_P_v_given_h(rbm::RestrictedBoltzmannMachines.RBM, Wᵀv::AbstractArray, h::AbstractVector)
    Wᵀv .- rbm.w' * RestrictedBoltzmannMachines.mean_v_from_h(rbm, h)
end

"""
    ∂ₕlog_P_v_given_h!(out, rbm, Wᵀv, h)

In-place version of [`∂ₕlog_P_v_given_h`](@ref).
"""
function ∂ₕlog_P_v_given_h!(out::AbstractArray, rbm::RestrictedBoltzmannMachines.RBM, Wᵀv::AbstractArray, h::AbstractVector)
    tmp = rbm.w' * RestrictedBoltzmannMachines.mean_v_from_h(rbm, h)
    @. out = Wᵀv - tmp
    return out
end


"""
    ∂ₕ²log_P_v_given_h(rbm, h)

Diagonal of the Hessian of `log P(v | h)` with respect to `h`, as a `Diagonal`. It does
not depend on `v`. Valid for binary (0/1) visible units only, since it uses
`Var[vᵢ | h] = mᵢ (1 - mᵢ)` where `m = E[v | h]`.
"""
function ∂ₕ²log_P_v_given_h(rbm::RestrictedBoltzmannMachines.RBM, h::AbstractVector)
    mean_v = RestrictedBoltzmannMachines.mean_v_from_h(rbm, h)
    Diagonal(-((rbm.w .^ 2)' * (mean_v .* (1 .- mean_v))))
end
