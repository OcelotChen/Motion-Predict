# Motion Predict

Motion Predict is a work in progress for previewing how a 3D character moves after an external force. The current prototype uses MuJoCo and a MyoSim body. You can start from a standing pose, apply a brief push to the chest, reset the body and export the motion and ground-contact forces.

## Run the viewer

On Windows, install 64-bit Python 3.13 with the Python launcher, then run this command from the project folder:

```powershell
.\run.cmd
```

The first launch installs the Python dependencies and extracts the body model. The viewer opens paused. Press **Space** to start the scheduled push. To choose the moment yourself, press **R** while paused, **Space** to start, then **P** to apply the push. **E** exports the recording. **R** saves the current recording and returns the model to its starting pose.

Recordings are saved under `outputs/standing_and_push/`. The [standing and push experiments](experiments/standing_and_push/) include the reference trials, their settings and the measurements used in the progress report.
