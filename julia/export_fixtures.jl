# Reference outputs every implementation must reproduce (tests/test_parity.py).
include("common.jl")

const ROOT = joinpath(@__DIR__, "..", "fixtures")

for file in sort(readdir(joinpath(ROOT, "graphs")))
    endswith(file, ".tsv") || continue
    name = replace(file, ".tsv" => "")
    A = read_graph(joinpath(ROOT, "graphs", file))
    n = size(A, 1)
    lambda_1, lambda_2, u = leading_eigen(A)
    (lambda_1 - lambda_2) / abs(lambda_1) > 1e-3 || error("$name: eigengap too small for a stable fixture")
    rng = Xoshiro(1)
    x0 = rand(rng, 0:2, n)
    orders = [randperm(rng, n) for _ in 1:50]
    x, f, _ = pcd_local_search(A, x0, pcd_params(n), it -> orders[it])
    vals = cl1_values(A, 200, 7)
    out = (graph = "graphs/$file",
           eig = (value = lambda_1, vector = u),
           pcd = (x0 = x0, orders = [o .- 1 for o in orders], x = x, objective = f),
           cl1 = (mean = mean(vals), sd = std(vals), reps = 200, seed = 7))
    write(joinpath(ROOT, "$name.json"), JSON3.write(out))
    println("wrote $name.json (lambda_1 = $lambda_1, gap = $(lambda_1 - lambda_2))")
end
