module EmissionGradientTests

# Checks the objective and gradient returned by `baum_value_gradient` against a direct
# computation and against central finite differences.

using Random
using Test

using DensityInterface: logdensityof
using RestrictedBoltzmannMachines: RBM, Binary

using HMMRBM

function finite_difference_gradient(f, x; ε=1e-6)
    map(eachindex(x)) do i
        e = zero(x)
        e[i] = ε
        (f(x .+ e) - f(x .- e)) / 2ε
    end
end

function random_problem(rng; N=7, M=4, T=40)
    rbm = RBM(Binary(randn(rng, N)'), Binary(randn(rng, M)'), randn(rng, N, M))
    V = Float64.(rand(rng, N, T) .< 0.5)  # visible units × time steps
    γ = rand(rng, T)                      # posterior weights of one state
    return rbm, V, γ
end

@testset "RBM emission densities are normalised" begin
    rng = MersenneTwister(10)
    N, M, K = 6, 3, 2
    rbm = RBM(Binary(randn(rng, N)'), Binary(randn(rng, M)'), randn(rng, N, M))
    all_v = [Float64.(digits(i; base=2, pad=N)) for i in 0:(2^N - 1)]  # every binary configuration

    single = HMMRBM.RBMEmission(rbm, randn(rng, M), 0.0)
    @test sum(v -> exp(logdensityof(single, v)), all_v) ≈ 1 rtol = 1e-10

    mixture = HMMRBM.RBMMultiEmission(rbm, randn(rng, K, M), randn(rng, K), 0.0)
    @test sum(v -> exp(logdensityof(mixture, v)), all_v) ≈ 1 rtol = 1e-10
end

@testset "RBMEmission objective and gradient" begin
    rng = MersenneTwister(11)
    rbm, V, γ = random_problem(rng)
    l2 = 0.1
    family = HMMRBM.RBMEmissionFamily(rbm, l2)
    h = randn(rng, size(rbm.w, 2))

    for obs_seq in (eachcol(V), collect.(eachcol(V)))
        f, grad! = HMMRBM.baum_value_gradient(family, obs_seq, γ)

        dist = HMMRBM.RBMEmission(rbm, h, l2)
        expected = sum(γ[t] * logdensityof(dist, V[:, t]) for t in eachindex(γ)) - l2 * sum(abs2, h)
        @test f(copy(h)) ≈ expected rtol = 1e-10

        g = similar(h)
        grad!(g, copy(h))
        @test g ≈ finite_difference_gradient(f, h) rtol = 1e-6 atol = 1e-6
    end
end

@testset "RBMMultiEmission objective and gradient" begin
    rng = MersenneTwister(12)
    rbm, V, γ = random_problem(rng)
    l2 = 0.1
    K, M = 3, size(rbm.w, 2)
    family = HMMRBM.RBMMultiEmissionFamily(rbm, l2)
    logits = randn(rng, K)
    hiddens = randn(rng, K, M)
    θ = HMMRBM.stack_vector_matrix(logits, hiddens)  # K × (M + 1), column 1 = logits
    x = vec(copy(θ))

    for obs_seq in (eachcol(V), collect.(eachcol(V)))
        f, grad! = HMMRBM.baum_value_gradient(family, obs_seq, γ)

        dist = HMMRBM.RBMMultiEmission(rbm, θ, l2)
        expected = sum(γ[t] * logdensityof(dist, V[:, t]) for t in eachindex(γ)) - l2 * sum(abs2, hiddens)
        @test f(copy(x)) ≈ expected rtol = 1e-10

        g = similar(x)
        grad!(g, copy(x))
        fd = finite_difference_gradient(f, x)
        g_logits, g_hiddens = HMMRBM.unstack_vector_matrix(reshape(g, K, M + 1))
        fd_logits, fd_hiddens = HMMRBM.unstack_vector_matrix(reshape(fd, K, M + 1))
        @test g_logits ≈ fd_logits rtol = 1e-6 atol = 1e-6
        @test g_hiddens ≈ fd_hiddens rtol = 1e-6 atol = 1e-6
    end
end

end # module
