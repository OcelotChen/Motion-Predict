# Motion Predict

Semester 1 experimental evidence for *Physics-Constrained Prediction of 3D Human Responses to External Forces*.

## M4 standing and chest-push checks

The 9 December 2026 snapshot contains seven MuJoCo trials on the same MyoSim body. Each loaded trial used a 50 N chest pulse for 0.200 s. [Measured results](results_from_trajectories.json) and [acceptance checks](acceptance.json) accompany the [per-trial configurations and trajectories](trials/).

| Report item | Evidence |
| --- | --- |
| Figure 3.1 | [Chest push at 2.100 s](figures/Figure_3_1.png) |
| Table 4.1 | [Measurements](results_from_trajectories.json) and [verification script](check_results.py) |
| Figure 4.1 | [Pelvis-height plot](figures/Figure_4_1_EN.png) and [plotted data](figures/figure4_1_data.csv) |
| Simulation | [Source](motion_demo/), [tests](tests/) and [test log](test_results.txt) |

From the repository root, run `py -3.13 check_results.py --figure-data my_figure4_1.csv` to recalculate the measurements and plot series. To run the viewer on Windows, use `RUN_M4.cmd`. [INDEX.txt](INDEX.txt) lists the controls and dependencies.

## Complete archive

Release `m4-50n-2026-12-09` contains `M4_50N_Evidence.zip`, including the 220.7 MB compiled body used for Figure 3.1. Extract the complete release archive to re-render the figure from its saved state. The [archive checksum](archive/M4_50N_Evidence.zip.sha256) and [per-file checksums](archive/SHA256SUMS.txt) identify the archived bytes.
