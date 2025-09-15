"""
Date: Sun 2023-11-12
Update: Fri 2025-09-12

Double pendulum experiment. Generate a bunnch of double pendulums with different intial conditions.

"""

using DrWatson
@quickactivate "DVG_illustrations"
using DiffEqGPU, CUDA, OrdinaryDiffEq, StaticArrays, ModelingToolkit, Symbolics
using ModelingToolkit: t_nounits as t, D_nounits as D
using Plots


@variables θ₁(t) θ₂(t) ω₁(t) ω₂(t) x₁(t) y₁(t) x₂(t) y₂(t)

@parameters m l g
l1, l2 = l, l  # keep lengths the same for simplicity

m1, m2 = m, m  # ditto

x1 = -l1 * sin(θ₁)

y1 = -l1 * cos(θ₁)

x2 = x1 - l2 * sin(θ₂)

y2 = y1 - l2 * cos(θ₂)

# KINETIC ENERGY

T1 = 1//2 * m1 * (D(x1)^2 + D(y1)^2)
T2 = 1//2 * m2 * (D(x2)^2 + D(y2)^2)

kin_dp = T1 + T2 |> expand_derivatives |> simplify

#POTENTIAL ENERGY

pot_dp = m1 * g * y1 + m2 * g * y2

Ldp = kin_dp - pot_dp  # Lagrangian

Dω₂ = Differential(ω₂)
Dθ1 = Differential(θ₁)
Dθ̇1 = Differential(D(θ₁))
Dθ2 = Differential(θ₂)
Dθ̇2 = Differential(D(θ₂))

# obtain the equations
sys_dp = [expand_derivatives(D(Dθ̇1(Ldp)) - Dθ1(Ldp)) ~ 0, expand_derivatives(D(Dθ̇2(Ldp)) - Dθ2(Ldp)) ~ 0]

# solve for D^2(θ₁) and D^2(θ₂)
E1, E2 = symbolic_linear_solve(sys_dp, [D(D(θ₁)), D(D(θ₂))]) .|> simplify

# build the system
@mtkbuild double_pend = ODESystem([D(D(θ₁))~E1,
                                 D(D(θ₂))~E2,
								x₁ ~ x1, y₁ ~ y1, x₂ ~ x2, y₂ ~ y2], t)

unknowns(double_pend)  # check order, which is weird for some reason

tsteps = 0:0.1:25
pend_dp = ODEProblem(double_pend, [θ₁=>-3π/2, D(θ₁)=>0.5, θ₂=>0.00, D(θ₂)=>0.0, g=>9.81, l=>0.5, m=>.1], extrema(tsteps))

dp_sol = solve(pend_dp)

# phase plots of the Cartesian coordinates
begin
	plot(dp_sol, idxs = (x₁, y₁))
	plot!(dp_sol, idxs = (x₂, y₂))
end

# ENSEMBLE PROBLEM

u0 = @SVector [Float32(-π/2), 0.5f0, 0.0f0, 0.0f0]

pars = @SVector [1.0f0, 9.81f0]
tspan = (0.0f0, 25.0f0)

pend_dp = ODEProblem(double_pend, u0, tspan, pars)

prob_func = (prob, i, repeat) -> remake(prob, u0 = 0.001@SVector(randn(Float32, 4))+u0)
monteprob = EnsembleProblem(pend_dp, prob_func = prob_func, safetycopy = false)
sol = solve(monteprob, Tsit5(), EnsembleThreads(), trajectories = 10_000, saveat = 0.10f0);

#=
# make pure julia
# sadly, compiling the functions does not make it compatible with GPU...
to_compute = [D(θ₁), D(θ₂), E1, E2]

to_compute = substitute.(to_compute, Ref(Dict(g=>9.81f0, l=>0.5f0, m=>.1f0)))

f_expr = build_function(to_compute, [θ₁, θ₂, D(θ₁), D(θ₂)])
f_dp = eval(f_expr[1])


f_dp(Float32[-1, 0, 0, 1])

double_pendulum(u, p, t) = f_dp(u)

pend_dp2 = ODEProblem(double_pendulum, u0, tspan, [])

prob_func = (prob, i, repeat) -> remake(prob, u0 = 0.001@SVector(randn(Float32, 4))+u0)
monteprob = EnsembleProblem(pend_dp2, prob_func = prob_func, safetycopy = false)
@time sol = solve(monteprob, GPUTsit5(), DiffEqGPU.EnsembleGPUKernel(CUDA.CUDABackend()),
    trajectories = 10_000,
    saveat = 1.0f0)
=#

# DOUBLE PENDULUM FRACTAL

n = 1000
m = n


Θ = [@SVector Float32[θ₂, θ₁, 0, 0,] for θ₁ in range(-π, π, n), θ₂ in range(-π, π, m)]

prob_func = (prob, i, repeat) -> remake(prob, u0 = Θ[i])

monteprob = EnsembleProblem(pend_dp, prob_func = prob_func, safetycopy = false)
sol = solve(monteprob, Tsit5(), EnsembleThreads(), trajectories = length(Θ), saveat = 0.10f0);

using Colors, Plots

angles2col(θ₁, θ₂) = HSV(rad2deg(θ₁%2pi), cos(θ₂), 1)

s = 6.1  # time

C = [angles2col(soli(s)[1], soli(s)[2]) for soli in sol]

C = reshape(C, size(Θ))

anim = @animate for t ∈ tsteps
    C = [angles2col(soli(t)[1], soli(t)[2]) for soli in sol]
	C = reshape(C, size(Θ))
	plot(C, framestyle=:none)
end

gif(anim, plotsdir("double_pend_fract.gif"), fps = 10)