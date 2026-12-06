# GPU Architecture Simulator

Abstract performance-model simulator for future / hypothetical GPU architectures.

No real NVIDIA or AMD hardware is simulated — all quantities (compute units, clock,
memory bandwidth, memory latency, interconnect latency, synchronization cost,
scheduler efficiency, frame-generation efficacy) are adjustable model parameters.

## Install / run

```bash
pip install numpy matplotlib   # optional, only for plotting extras
python run_sim.py               # full report: 10k frames x 4 game profiles x 2 architectures
python run_sim.py --frames 2000 --profile esports
python run_sim.py --sweep      # parameter sweep + break-even analysis
```

## Models

* **Architecture A** — traditional monolithic GPU: 100 CUs, shared memory subsystem,
  single render pipeline / single scheduler.
* **Architecture B** — four GPU tiles: 25 CUs per tile, unified VRAM pool, high-speed
  tile interconnect, dynamic workload scheduler.

Frame time is the sum of compute, memory bandwidth/latency, synchronization,
interconnect and (optional) CPU-stage components.

## Workloads

Frames are split into four workload types:

* Geometry
* Rasterization
* Ray tracing
* AI / frame generation

## Frame generation

Experimental mode: frame generation can compensate temporary tile bottlenecks by
synthesizing intermediate frames. Engaged when a tile reaches a utilization
threshold; efficacy reduces effective frame render cost.

## Metrics per run

* Average FPS
* 1% low FPS (99th percentile frame time)
* Frame-time variance / coefficient of variation
* Tile utilization (ASCII bar chart)
* Bottleneck component analysis

## Parameter sweeps & break-even

Scheduler model (tiled design):

- Fixed scheduler overhead: `scheduler_overhead` (default 0.05 = 5%)
- Sliding-window / predictive load-balancing gain: `load_balancing_gain` (0–15%)
- Effective tiled scheduler efficiency = `1 - scheduler_overhead + load_balancing_gain`

Frame generation (experimental): engaged when a tile reaches the utilization
threshold; efficacy reduces effective frame render cost.

Swept axes:

- Interconnect latency: 1–100 ns
- Scheduler overhead: 50–100% (and load-balancing gain 0–15%)
- Frame-generation efficacy: 0–100%

Break-even: minimum interconnect latency at which the tiled architecture becomes
faster than the monolithic one.

## Question under test

> Can four smaller GPU tiles plus frame generation outperform a monolithic GPU
> with the same total compute budget?

See `python run_sim.py --sweep`.
