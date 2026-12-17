using SignedRoles, SparseArrays, Random, LinearAlgebra, Statistics, JSON3

BLAS.set_num_threads(1)

function read_graph(path)
    open(path) do io
        n, m = parse.(Int, split(readline(io)))
        I = Vector{Int}(undef, m); J = Vector{Int}(undef, m); V = Vector{Float64}(undef, m)
        for k in 1:m
            a, b, s = parse.(Int, split(readline(io)))
            I[k] = a + 1; J[k] = b + 1; V[k] = s
        end
        return sparse(vcat(I, J), vcat(J, I), vcat(V, V), n, n)
    end
end

pcd_params(n) = PCDParams(; k = 2, alpha = 1.0, beta = 1 / n, max_iter = 50)

function random_search(A, rng)
    n = size(A, 1)
    x0 = rand(rng, 0:2, n)
    x, _, _ = pcd_local_search(A, x0, pcd_params(n), _ -> randperm(rng, n))
    return x
end

cl1_replicate(A, rng) = (B = permute_signs(A, rng); antagonism_stats(B, pcd_bipartition(B)).pol_e)

function run_kernel(kernel, A, rng)
    kernel == "permute_signs" && return @elapsed permute_signs(A, rng)
    kernel == "cl1_replicate" && return @elapsed cl1_replicate(A, rng)
    B = permute_signs(A, rng)
    kernel == "leading_eigen" && return @elapsed leading_eigen(B)
    kernel == "pcd_local_search" && return @elapsed random_search(B, rng)
    error("unknown kernel $kernel")
end

function cl1_values(A, reps, seed)
    vals = Vector{Float64}(undef, reps)
    Threads.@threads for r in 1:reps
        vals[r] = cl1_replicate(A, Xoshiro(seed + r))
    end
    return vals
end

function eig_json(A)
    lambda_1, _, u = leading_eigen(A)
    return (value = lambda_1, vector = u)
end
