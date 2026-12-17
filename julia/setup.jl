# The benchmark environment develops SignedRoles from the paper repo, at
# SIGNED_PAPER or next to this repo.
using Pkg
Pkg.activate(@__DIR__)
paper = get(ENV, "SIGNED_PAPER", normpath(joinpath(@__DIR__, "..", "..", "signed-networks-cleavages")))
Pkg.develop(path = joinpath(paper, "julia", "SignedRoles"))
Pkg.add("JSON3")
Pkg.instantiate()
println("SignedRoles from ", paper)
