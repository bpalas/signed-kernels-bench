using SignedRoles, SparseArrays, Random, LinearAlgebra, Statistics, JSON3

const KrylovKit = SignedRoles.KrylovKit

BLAS.set_num_threads(1)
KrylovKit.disable_threads()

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

function leading1(A)
    n = size(A, 1)
    if n <= 100
        F = eigen(Symmetric(Matrix(A)))
        lambda, u = F.values[end], F.vectors[:, end]
    else
        vals, vecs, info = KrylovKit.eigsolve(A, fill(1 / sqrt(n), n), 1, :LR;
            issymmetric = true, tol = 1e-10, krylovdim = min(n, 60), maxiter = 500)
        info.converged >= 1 || error("eigsolve did not converge")
        lambda, u = real(vals[1]), real.(vecs[1])
    end
    u = u ./ norm(u)
    u[argmax(abs.(u))] < 0 && (u .*= -1)
    return lambda, u
end

function pcd_labels(x)
    return [b == 1 ? 1 : b == 2 ? -1 : 0 for b in x]
end

function cl1_replicate(A, rng)
    n = size(A, 1)
    p = pcd_params(n)
    B = permute_signs(A, rng)
    _, u = leading1(B)
    best_x, best_f = nothing, -Inf
    for _ in 1:5
        x, f, _ = pcd_local_search(B, rand(rng, 0:2, n), p, _ -> randperm(rng, n))
        f > best_f && ((best_x, best_f) = (x, f))
    end
    x, f, _ = pcd_local_search(B, [s >= 0 ? 1 : 2 for s in u], p, _ -> randperm(rng, n))
    f > best_f && ((best_x, best_f) = (x, f))
    return antagonism_stats(B, pcd_labels(best_x)).pol_e
end

function prepare(kernel, A, rng)
    n = size(A, 1)
    kernel == "permute_signs" && return () -> permute_signs(A, rng)
    kernel == "cl1_replicate" && return () -> cl1_replicate(A, rng)
    B = permute_signs(A, rng)
    kernel == "leading_eigen" && return () -> leading1(B)
    if kernel == "pcd_local_search"
        x0 = rand(rng, 0:2, n)
        return () -> pcd_local_search(B, x0, pcd_params(n), _ -> randperm(rng, n))
    end
    error("unknown kernel $kernel")
end

function run_kernel(kernel, A, rng)
    f = prepare(kernel, A, rng)
    return @elapsed f()
end

function cl1_values(A, reps, seed)
    tasks = [Threads.@spawn cl1_replicate(A, Xoshiro(seed + r)) for r in 1:reps]
    return Float64.(fetch.(tasks))
end

function eig_json(A)
    lambda_1, u = leading1(A)
    return (value = lambda_1, vector = u)
end
