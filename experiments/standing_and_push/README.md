# Standing and push experiments

These trials check whether the model can stand under internal joint control, whether the applied impulse matches the requested force, and whether repeating a push after reset reproduces the same movement.

All seven trials used the same body and initial stance. The loaded trials used a 50 N chest push for 0.200 s starting at 2.000 s. The direction stays fixed in room coordinates as the application point moves with the chest.

| Trial | Condition |
| --- | --- |
| `quiet_stance` | Ten seconds of standing without a push |
| `forward`, `forward_repeat` | Forward push, repeated after reset |
| `backward`, `lateral` | Same pulse directed backwards or sideways |
| `uncontrolled_stance`, `uncontrolled_forward` | Joint servos disabled, with and without a push |

Each [trial folder](trials/) contains its configuration, measured trajectory and summary. [Results](results_from_trajectories.json) include the impulse, first fall flag and peak floor penetration. The [figures](figures/) show the chest application point and the forward and backward pelvis-height traces.

## Reproduce the results

From the project root, run the seven trials or check the stored measurements:

```powershell
.\run.cmd --suite --no-visuals
py -3.13 check_results.py --figure-data pelvis_height.csv
```

Use a new CSV name for each export. After the viewer has been set up, `.\.venv\Scripts\python.exe check_results.py --states` also compares the saved positions and velocities after reset.

The [December project download](https://github.com/OcelotChen/Motion-Predict/releases/tag/prototype-2026-12-09) includes the compiled model for replaying the recorded chest frame. From the extracted project, run:

```powershell
.\.venv\Scripts\python.exe make_figures.py experiments/standing_and_push/trials experiments/standing_and_push/figures/figure4_1_data.csv rebuilt_figures
```

The [original simulation source](https://github.com/OcelotChen/Motion-Predict/tree/603195314b21e6722c4248db733284dd760c91ee/motion_demo) matches the code hashes in the recorded trial configurations.
