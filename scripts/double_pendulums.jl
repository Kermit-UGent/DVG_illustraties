"""
Date: Sun 2023-11-12
Update: Thu 2023-11-16

Double pendulum experiment. Generate a bunnch of double pendulums with different intial conditions.

"""

using DrWatson
@quickactivate "DVG_illustrations"
using DiffEqGPU, CUDA, OrdinaryDiffEq, StaticArrays, ModelingToolkit, Symbolics

const g = 9.81f0

function doublePendulum2!(du,u,p,t)
    du[1] = u[3]
    du[2] = u[4]
    cosO1O2 = cos( u[1] - u[2] )
    sinO1O2 = sin( u[1] - u[2] )
    alpha_1 = ( 3.0f0 / 8.0f0 ) * cosO1O2
    alpha_2 = ( 3.0f0 / 2.0f0 ) * cosO1O2
    det_recip = 1 - alpha_1 * alpha_2
    f1 = - ( 3.0f0 / 8.0f0 ) * u[4] * u[4] * sinO1O2 - ( 9.0f0 * g / 8.0f0 ) * sin( u[1] )
    f2 = ( 3.0f0 / 2.0f0 ) * u[3] * u[3] * sinO1O2 - ( 3.0f0 * g / 2.0f0 ) * sin( u[2] )
    
    # f_1 - \alpha f_2
    du[3] = ( f1 - alpha_1 * f2 ) / det_recip
    du[4] = ( f2 - alpha_2 * f1 ) / det_recip
end
# Coupled First Order ODE Solver
u0 = Float32[π/2,π/2,0.,0.]
prob3 = ODEProblem(doublePendulum2!,u0,(0.0, 100.0))
sol=solve(prob3, dt=0.01);


function lorenz(u, p, t)
    σ = p[1]
    ρ = p[2]
    β = p[3]
    du1 = σ * (u[2] - u[1])
    du2 = u[1] * (ρ - u[3]) - u[2]
    du3 = u[1] * u[2] - β * u[3]
    return SVector{3}(du1, du2, du3)
end

function pendulum(u, p, t)
    l, m = p
    θ = p[1]
    dθ = p[2]
    ddθ = - g * m / l * sin(θ)
    return SVector{2}(dθ, ddθ)
end

@parameters l m
@variables t x(t) y(t) θ(t)
D = Differential(t)

L = m * g * y - m * (D(x)^2 + D(y)^2)

Dθ = Differential(θ)
Dθ′ = Differential(D(θ))
D(Dθ′(L)) ~ Dθ(L)
eqs = [y ~ -l * sin(θ), D(Dθ′(L)) ~ Dθ(L)]

@named sys = ODESystem(eqs)



u0 = @SVector [0f0, 0f0, 0f0, 1.2f0]
tspan = (0.0f0, 20.0f0)
p = @SVector [1f0, 1f0]
prob = ODEProblem{false}(doublePendulum2!, u0, tspan, [])
prob_func = (prob, i, repeat) -> remake(prob, u0 = (@SVector [0f0, 0f0, 0f0, Float32(i/10_000)]))
monteprob = EnsembleProblem(prob, prob_func = prob_func, safetycopy = false)

@time sol = solve(monteprob, GPUTsit5(), EnsembleGPUKernel(CUDA.CUDABackend()),
    trajectories = 10_000, adaptive = false, dt = 0.1f0)