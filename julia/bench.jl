const T0 = time()
include("common.jl")

const SUB = ARGS[1]
const OPTS = Dict(ARGS[i] => ARGS[i+1] for i in 2:2:length(ARGS)-1)
opt(k) = OPTS["--$k"]
intopt(k) = parse(Int, opt(k))
function rss()
    for line in eachline("/proc/self/status")
        startswith(line, "VmHWM:") && return parse(Int, split(line)[2]) / 1024
    end
    error("VmHWM not found in /proc/self/status")
end

const A = read_graph(opt("graph"))

if SUB == "measure"
    kernel, reps, warmup, threads, seed = opt("kernel"), intopt("reps"), intopt("warmup"), intopt("threads"), intopt("seed")
    for w in 1:warmup
        run_kernel(kernel, A, Xoshiro(seed + 1_000_000 + w))
    end
    if threads > 1 && warmup > 0
        wait.([Threads.@spawn(prepare(kernel, A, Xoshiro(seed + 1_000_000 + w))()) for w in 1:warmup])
    end
    println("startup,", time() - T0)
    if threads == 1
        for r in 1:reps
            t = run_kernel(kernel, A, Xoshiro(seed + r))
            println(kernel, ",1,", r, ",", t, ",", rss())
        end
    else
        jobs = [prepare(kernel, A, Xoshiro(seed + r)) for r in 1:reps]
        wall = @elapsed wait.([Threads.@spawn job() for job in jobs])
        println(kernel, ",", threads, ",-1,", wall / reps, ",", rss())
    end
elseif SUB == "eig"
    print(JSON3.write(eig_json(A)))
elseif SUB == "pcd-replay"
    fx = JSON3.read(read(opt("fixture"), String))
    orders = [Int.(o) .+ 1 for o in fx.pcd.orders]
    x, f, _ = pcd_local_search(A, Int.(fx.pcd.x0), pcd_params(size(A, 1)), it -> orders[it])
    print(JSON3.write((x = x, objective = f)))
elseif SUB == "cl1-stats"
    vals = cl1_values(A, intopt("reps"), intopt("seed"))
    print(JSON3.write((mean = mean(vals), sd = std(vals), reps = length(vals))))
else
    error("unknown subcommand $SUB")
end
