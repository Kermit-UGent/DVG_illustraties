using ModelingToolkit, DifferentialEquations
using Plots, PlutoUI
using StaticArrays, CUDA
using ModelingToolkit: t_nounits as t, D_nounits as D

using BenchmarkTools

## Single pendulum

@variables θ(t)
@parameters m g l

eq_pend = m * D(D(θ)) ~ - g/l *sin(θ)

@mtkbuild pendulum = ODESystem(eq_pend, t)

pend_prob = ODEProblem(pendulum, [θ=>-π/2, D(θ)=>0], (0, 10), [g=>9.81, l=>1/2, m=>1])

@btime sol_pen = solve(pend_prob)

plot(sol_pen)

u0 = @SVector [Float32(-π/2), 0.0f0]

pars = @SVector [0.5f0, 9.81f0, 1f0]

pend_prob2 = ODEProblem(pendulum, u0, (0f0, 10f0), pars)

@btime sol_pen2 = solve($pend_prob2)

pend_prob3 = ODEProblem(pendulum, cu(u0), (0f0, 10f0), cu(pars))

@btime solve($pend_prob3)