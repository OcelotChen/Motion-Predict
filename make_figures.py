"""Render the two evidence figures from recorded simulation states and the exported plot series."""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from check_results import trial_folder
from motion_demo.fullbody_recording import decorate, view_options


def render_frame(trial, target):
    with (trial/"trajectory.csv").open(encoding="utf-8-sig") as stream:
        row = next(row for row in csv.DictReader(stream) if abs(float(row["time_s"])-2.100) < 1e-10)
    row = {k: float(v) for k,v in row.items()}
    assert row["force_y_n"] == -50 and row["force_x_n"] == row["force_z_n"] == 0
    model = mujoco.MjModel.from_binary_path(str(trial/"model.mjb"))
    model.vis.global_.offwidth = 800
    model.vis.global_.offheight = 800
    data = mujoco.MjData(model)
    camera, options = view_options()
    snapshot=trial/"figure_state_2100.npz"
    with np.load(snapshot if snapshot.exists() else trial/"trajectory.npz", allow_pickle=False) as arrays:
        for key in ("qpos","qvel","act","ctrl","qfrc_applied","xfrc_applied"):
            getattr(data,key)[:] = arrays[key] if snapshot.exists() else arrays[key][int(row["step"])]
    mujoco.mj_forward(model,data)
    with mujoco.Renderer(model,height=730,width=720) as renderer:
        renderer.update_scene(data,camera=camera,scene_option=options)
        decorate(renderer.scene,model,data,row)
        im = Image.fromarray(renderer.render().copy())
        left, right = renderer.scene.camera
        centre = (left.pos + right.pos) / 2
        front = np.asarray(left.forward, dtype=float)
        up = np.asarray(left.up, dtype=float)
        side = np.cross(front, up)
        point = np.array([row[f"point_{a}_m"] for a in "xyz"])
        offset = point-centre
        pixel_scale = im.height*left.frustum_near/((left.frustum_top-left.frustum_bottom)*(offset@front))
        x = im.width/2 + pixel_scale*(offset@side)
        y = im.height/2 - pixel_scale*(offset@up)
    draw=ImageDraw.Draw(im)
    draw.ellipse((x-6,y-6,x+6,y+6),outline="#ff9a28",width=3)
    draw.line((x+6,y,x+44,y-13,x+71,y-13),fill="#ff9a28",width=2)
    font=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",19)
    for i,line in enumerate([f"{row['time_s']:.3f} s",f"Chest  |  {np.linalg.norm([row[f'force_{a}_n'] for a in 'xyz']):.0f} N","World (" + ", ".join(f"{row[f'force_{a}_n']:.0f}" for a in "xyz") + ") N"]):
        draw.text((704,16+i*26),line,anchor="ra",font=font,fill="white",stroke_width=1,stroke_fill="#262c34")
    im.save(target/"Figure_3_1.png")


def plot_chart(series, target):
    with series.open(encoding="utf-8") as stream:
        rows=list(csv.DictReader(stream))
    col=lambda key: np.asarray([float(r[key]) for r in rows])
    time=col("time_s")
    for lang in ("EN","ZH"):
        zh=lang=="ZH"
        with plt.rc_context({"font.family":"Microsoft YaHei" if zh else "DejaVu Sans","font.size":11}):
            fig,ax=plt.subplots(figsize=(7.44,3.66),layout="constrained")
            ax.axvspan(2,2.2,color=".83")
            for side,label,color,ls in [("forward","前推" if zh else "Forward","#25496a","-"),("backward","后推" if zh else "Backward","#884721","--")]:
                y=col(side+"_pelvis_height_m")
                ax.plot(time,y,color=color,lw=1.8,ls=ls,label=label)
                flagged=np.flatnonzero(col(side+"_fall_flag"))
                if len(flagged):
                    i=flagged[0]
                    ax.plot(time[i],y[i],"o",ms=6,color=color)
                    ax.annotate(f"{time[i]:.3f} s",(time[i],y[i]),xytext=(10,8),textcoords="offset points",fontsize=10)
            ax.set_xlim(0,8)
            ax.set_xlabel("仿真时间（s）" if zh else "Simulation time (s)")
            ax.set_ylabel("骨盆高度（m）" if zh else "Pelvis height (m)")
            ax.legend(loc="center right",frameon=False)
            ax.spines[["right","top"]].set_visible(False)
            ax.grid(axis="y",alpha=.21)
            fig.savefig(target/f"Figure_4_1_{lang}.png",dpi=200)
            plt.close(fig)


if __name__ == "__main__":
    run, series, target = map(Path,sys.argv[1:])
    target.mkdir(exist_ok=True,parents=True)
    render_frame(trial_folder(run,"forward"),target)
    plot_chart(series,target)

