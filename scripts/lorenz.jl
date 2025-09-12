#=
Date: S 2023-11-18

A vanilla Lorenz attractor (on GPU)
=#

using DrWatson
@quickactivate "DVG_illustrations"
using DiffEqGPU, CUDA, OrdinaryDiffEq, StaticArrays, Plots, ProgressBars, Colors

const g = 9.81f0

function lorenz(u, p, t)
    σ = p[1]
    ρ = p[2]
    β = p[3]
    du1 = σ * (u[2] - u[1])
    du2 = u[1] * (ρ - u[3]) - u[2]
    du3 = u[1] * u[2] - β * u[3]
    return SVector{3}(du1, du2, du3)
end

tend = 12f0
dt=0.01f0
Δt = 0.5  # for animation
n_curves = 50

u0 = @SVector [1.0f0; 5f0; 10f0]
tspan = (0.0f0, tend)
p = @SVector [10.0f0, 28.0f0, 8 / 3.0f0]
prob = ODEProblem{false}(lorenz, u0, tspan, p)
prob_func = (prob, i, repeat) -> remake(prob, p = (@SVector randn(Float32, 3)) ./ 1000 .+ p )
monteprob = EnsembleProblem(prob, prob_func = prob_func, safetycopy = false)

@time sol = solve(monteprob, GPUTsit5(), EnsembleGPUKernel(CUDA.CUDABackend()),
    trajectories = 1_000, adaptive = false; dt)

plot(sol[1], idxs=(1,2,3))


tsteps = sol[1].t
nsteps = length(tsteps)
tsteps_plot = 1:2:nsteps

nframes = length(tsteps_plot)

colors = palette(:lisbon, n_curves)

anim = @animate for i in ProgressBar(tsteps_plot)
    t = tsteps[i]
    p = plot(
        title = "t = $(round(t, digits = 2))", axis=([], false), background_color=:black)
    for k in 1:n_curves
        plot!(p, sol[k][1:i], idxs = (1,2,3), label = "", lw=2, alpha=0.7, color=colors[k])
    end
    p
end

gif(anim, plotsdir("lorenz_tend=$(tend)_dt=$(dt)_ncurves=$(n_curves).gif"); fps = 10)
