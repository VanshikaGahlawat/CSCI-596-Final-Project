<div align="center">
  <h1><b>CSCI 596 Final Project<br>Real-Time GPU Fluid Simulation with Experimental Validation</b></h1>
</div>
<table align="center">
  <tr>
    <td align="center"><img src="asset/flowlab/playground.gif" alt="Playground mode: stirring dye through a free fluid" width="420"></td>
    <td align="center"><img src="asset/flowlab/wind_tunnel.gif" alt="Wind-tunnel mode: Kármán vortex street behind a cylinder" width="420"></td>
  </tr>
  <tr>
    <td align="center"><b>Playground</b>: stir dye through a free fluid</td>
    <td align="center"><b>Wind tunnel</b>: vortex shedding behind a cylinder</td>
  </tr>
</table>

## Overview
A real-time 2D fluid simulation that runs entirely on the GPU in the browser (JavaScript + WebGL). It solves the
incompressible Navier–Stokes equations every frame and has two modes:

- **Playground:** drag on the canvas to stir coloured dye through a free fluid.
- **Wind tunnel:** uniform flow past a solid obstacle. You can measure vortex shedding and compare it with experimental data.

The goal is to check how *physically accurate* a real-time solver running at 60 fps can be, and which numerical
choices limit that accuracy.

<p align="center">
  <img src="asset/flowlab/full_ui.png" alt="The app in wind-tunnel mode: simulation, controls, vortex-shedding and validation panels" width="800">
</p>

## How the solver works
Each time step runs as a sequence of GPU shader passes over a grid (every cell is updated in parallel):

1. **Advection:** velocity and dye are carried along the flow (semi-Lagrangian or MacCormack).
2. **Viscosity:** velocity is diffused with ν = UD/Re in wind-tunnel mode.
3. **Pressure projection:** a Jacobi solve of the pressure Poisson equation makes the flow divergence-free (incompressible).
4. **Boundary conditions:** inflow, outflow, channel walls and no-slip obstacle surfaces.

## Features
| Feature | Details |
|---|---|
| **Wind-tunnel mode** | Uniform inflow (left), zero-gradient outflow with p = 0 (right), free-slip channel walls. Obstacles: circular cylinder, square, flat plate, NACA 0012 aerofoil, ellipse, wedge, tandem cylinders, or **walls you draw** (Shift-drag). Drag the obstacle to move it, and adjust its size and angle of attack. |
| **Physically parameterized solver** | Fixed time step, explicit viscous diffusion set by the Reynolds number (sub-stepped for stability), obstacle-aware divergence/Jacobi/gradient passes (no-slip, Neumann pressure at walls), warm-started pressure, fp32 textures when available. |
| **Advection schemes** | 1st-order semi-Lagrangian or 2nd-order **MacCormack** with a min/max limiter (Selle et al. 2008), switchable at run time. |
| **Measurement** | A GPU probe in the wake records the transverse velocity v(t). The shedding frequency comes from hysteresis zero-crossings after a settling period, reported as the **Strouhal number St = fD/U**. |
| **Validation** | One-click **Re sweep** (Re = 60 to 200) that plots St(Re) against Roshko's (1954) experimental correlation St = 0.212 − 4.5/Re, with a results table and CSV export. |
| **Scientific visualization** | Colour-mapped **vorticity** (ωD/U), **speed** (\|u\|/U) and **pressure coefficient** Cp, with a colour bar and adjustable range. Also **velocity arrow glyphs** and 4,096 GPU-advected **tracer particles** (RK2). |

## Running it
Serve the folder with any static web server:

```bash
python3 -m http.server 8000
```

Then open <http://localhost:8000> in Chrome. The app starts in Playground mode; choose **Wind tunnel** from the Mode menu.
Links can also open a specific set-up, for example
`http://localhost:8000/#tunnel&view=vorticity&particles` or `#tunnel&shape=airfoil&view=pressure`.

## Results
<p align="center"><img src="asset/flowlab/tunnel_dye.png" width="45%"> <img src="asset/flowlab/tunnel_vorticity.png" width="45%"></p>
<p align="center"><em>Kármán vortex street behind a circular cylinder at Re = 100: smoke-rake dye (left), vorticity ωD/U with tracers (right). The ring marks the velocity probe.</em></p>

**Validation: Strouhal number vs Reynolds number.** Circular cylinder, D = 16 cells, U = 48 cells/s,
324 × 192 grid (blockage D/H = 1/12), Δt = 1/60 s, 60 Jacobi iterations, fp32. Each point is averaged over ≥ 8 shedding
periods after a settling time of 40 D/U. Raw data are in [`results/strouhal_sweep.csv`](results/strouhal_sweep.csv).

<p align="center"><img src="results/strouhal_vs_re.png" width="70%"></p>

| Re | St, MacCormack | St, semi-Lagrangian | Roshko (1954) | Error, MacCormack | Error, semi-Lagrangian |
|---:|---:|---:|---:|---:|---:|
| 60  | 0.144 | 0.135 | 0.137 | +5.0 % | −1.8 % |
| 80  | 0.156 | 0.144 | 0.156 | −0.1 % | −7.8 % |
| 100 | 0.163 | 0.150 | 0.167 | −2.2 % | −10.3 % |
| 125 | 0.170 | 0.155 | 0.176 | −3.2 % | −12.0 % |
| 150 | 0.175 | 0.159 | 0.182 | −3.7 % | −12.9 % |
| 200 | 0.182 | 0.163 | 0.190* | −4.1 % | −13.8 % |

\* Roshko's correlation is fitted over 50 ≤ Re < 200, so Re = 200 is at the edge of its range. Regular (laminar) vortex streets occur for Re ≈ 40–150.

**What this shows**
- With 2nd-order MacCormack advection, the solver reproduces the measured St(Re) trend to within about 5 % across the
  laminar shedding range, and to within 2 % at Re = 80 to 100. That is good agreement for a real-time solver running at 60 fps.
- The 1st-order semi-Lagrangian scheme falls further below experiment as Re grows (−2 % to −14 %).
  Linear interpolation at the back-traced point adds numerical viscosity ν_num ≈ Δx²·α(1−α)/(2Δt) ≈ 4.8 cells²/s
  at our Courant number α = 0.8. That is comparable to the physical ν = UD/Re (7.7 cells²/s at Re = 100, 3.8 at Re = 200),
  so the *effective* Reynolds number falls well below the nominal one, and the gap widens as Re grows.
  MacCormack's error-compensation step removes most of this diffusion.
- The remaining differences are consistent with the limits of the set-up: a cylinder only 16 cells across,
  modest blockage (which normally *raises* St slightly), a short domain (inlet about 4D upstream), and an inexact
  Jacobi pressure solve.

<p align="center"><img src="asset/flowlab/airfoil_pressure.png" width="60%"></p>
<p align="center"><em>NACA 0012 at 12° angle of attack: pressure coefficient Cp with velocity glyphs. The plot shows stagnation (red) at the leading edge and suction (blue) over the upper surface.</em></p>

**Reproducing the results.** Click **Run Re sweep** in the app and export the CSV, or run it headlessly with
`node tools/run_sweep.mjs` (see the header of that file), then run `python3 tools/plot_sweep.py`.

## References
- A. Roshko, *On the development of turbulent wakes from vortex streets*, NACA Report 1191 (1954).
- A. Selle et al., *An unconditionally stable MacCormack method*, J. Sci. Comput. 35 (2008).
- J. Stam, *Stable Fluids*, SIGGRAPH (1999).
- M. Harris, *Fast Fluid Dynamics Simulation on the GPU*, GPU Gems, ch. 38 (2004).

## Acknowledgements
Builds on the open-source [WebGL-Fluid-Simulation](https://github.com/PavelDoGreat/WebGL-Fluid-Simulation) (MIT, P. Dobryakov).
