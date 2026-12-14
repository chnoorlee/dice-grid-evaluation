"""Reproduce the paper data plot and orthogonal mask audit (latter needs local replay)."""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
DATA = BASE / "geometry/results"
plt.rcParams.update({"font.size": 8.5, "pdf.fonttype": 42, "axes.linewidth": .6,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.labelcolor": "#243543", "text.color": "#1c3243",
                     "axes.edgecolor": "#79909d", "xtick.color": "#334652",
                     "ytick.color": "#334652", "xtick.major.size": 3, "ytick.major.size": 3})
TEAL, RED, INK = "#09736e", "#bd4613", "#183d57"


def stroke_plot(scores, folder):
    cases = scores.pivot(index="case", columns="model")
    origin = cases.physical.UW - cases.physical.PN
    near = cases.near.UW - cases.near.PN
    t = .005000001
    rev = (origin * near < 0) & (abs(origin) > t) & (abs(near) > t)
    pairs = pd.read_csv(DATA / "pairs.csv").query("scope=='all' & seed=='avg' & pair=='UW-PN'")
    first = pairs.set_index("rule").loc["near"]
    if rev.sum() != first.strict or len(near) != 52 or not np.all(near > origin):
        raise ValueError("Unexpected scoring ledger")
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.85, 2.62))
    fig.subplots_adjust(left=.09, bottom=.21, top=.83, right=.975, wspace=.55)
    left.grid(axis="y", color="#e0e8eb", linewidth=.6)
    for pick, marker, color, title in [(~rev, "o", TEAL, "Other cases"), (rev, "D", RED, "Strict reversal")]:
        left.scatter(cases.angle.UW[pick], (near-origin)[pick]*100, c=color, marker=marker,
                     s=20 if marker=="o" else 34, edgecolor="white", linewidth=.45, zorder=3, label=title)
    left.set(xlim=(-.3,29), ylim=(0,7.9), xlabel="Relative angle (degrees)",
             ylabel="Change in margin (points)", yticks=[0,2,4,6])
    left.legend(loc="upper center", ncol=2, fontsize=7.5, frameon=False, handletextpad=.2, columnspacing=.8)
    left.set_title("A    Nearest label, per case", loc="left", pad=10, weight="bold", fontsize=9)
    right.set_title("B    Mean margin, 52 cases", loc="left", pad=10, weight="bold", fontsize=9)
    right.axvspan(-.5,.5, color="#e2eaee", zorder=0)
    right.axvline(0, color="#647a83", linewidth=.6)
    for y, (row, key) in enumerate([(first,"phys")]+[(r,"sampled") for _,r in pairs.iterrows()]):
        pt = row[key]*100
        right.errorbar(pt, y, xerr=[[pt-100*row[key+"_lo"]],[100*row[key+"_hi"]-pt]],
                       color=INK if y==0 else TEAL, capsize=3, lw=1.15,
                       marker="s" if y==0 else "o", ms=4.7)
    right.set(ylim=(3.58,-.58), xlim=(-10.8,3.25), yticks=range(4),
              yticklabels=["Physical", "Label", "Probability", "Logit"],
              xlabel="U-W minus P-N (points)", xticks=[-10,-8,-6,-4,-2,0,2])
    right.tick_params(axis="y", length=0)
    fig.savefig(folder / "stroke_margins.pdf", metadata={"CreationDate":None})
    plt.close(fig)
    return cases.index[rev][0]


def spatial_plot(case, scores, folder, replay):
    sys.path.insert(0, str(BASE / "geometry"))
    from polyhedron import intersect_cells, parallelepiped_faces, rational_map, voxel_volume
    from score import unpack, sha
    path = replay / (case+".npz")
    if json.loads((DATA / "hashes.json").read_bytes())[case] != sha(path):
        raise ValueError("Replay hash mismatch")
    item = next(x for x in json.loads((DATA/"input_audit.json").read_bytes()) if x["case"] == case)
    aff, world = np.array(item["N"]), np.array(item["W"])
    spacing = np.linalg.norm(aff[:3,:3],axis=0)
    with np.load(path) as pack:
        ref = unpack(pack, "ref", item["Nshape"])
        pred = unpack(pack, "UW_avg", item["Wshape"])
        near = np.zeros_like(ref)
        pts = pack["UW_avg_near"]
        if np.any(pts < 0) or np.any(pts >= ref.shape):
            raise ValueError("This display expects all sampled foreground inside the native frame.")
        near[tuple(pts.T)] = True
    mat = np.array(rational_map(aff,world),dtype=float)
    lin = mat[:3,:3]
    vol = float(voxel_volume(aff)/voxel_volume(world))
    values = intersect_cells(np.argwhere(np.ones_like(ref)), np.ascontiguousarray(pred), lin, mat[:3,3],
                             parallelepiped_faces(lin), abs(lin).sum(axis=1)*.5, vol).reshape(ref.shape)/vol
    row = scores.loc[(scores.case == case) & (scores.model == "UW")].iloc[0]
    if (values.min() < -1e-9 or values.max() > 1+1e-9 or
        abs(2*values[ref].sum()/(ref.sum()+pred.sum()/vol) - row.physical) > 1e-9 or
        abs(2*near[ref].sum()/(ref.sum()+near.sum()) - row.near) > 1e-9):
        raise ValueError("Displayed arrays and held-out scores disagree")
    cmap = LinearSegmentedColormap.from_list("fraction", ["#eff3f4","#a3d1d6","#47889b","#12365a"])
    fig, axes = plt.subplots(2,3,figsize=(6.85,4.63))
    fig.subplots_adjust(left=.02, bottom=.125, top=.94, right=.98, wspace=.07, hspace=.16)
    fig.legend(handles=[Line2D([0],[0], color="#b23919", label="Reference"),
                        Line2D([0],[0], color="#3d2860", ls="--", label="Nearest label")],
               loc="lower left", bbox_to_anchor=(.015,.006), ncol=2, fontsize=8, frameon=False)
    for col,(k,plane) in enumerate([(2,"Axial"),(1,"Coronal"),(0,"Sagittal")]):
        i,j = [x for x in range(3) if x != k]
        z = int(np.argmax(ref.sum(axis=(i,j))))
        r, u, h = [a.take(z,axis=k).T for a in (ref, values, near)]
        print(case, plane, z)
        width, height = spacing[i]*r.shape[1], spacing[j]*r.shape[0]
        cy,cx = (np.argwhere(r).mean(axis=0)+.5)*spacing[[j,i]]
        half = 36.
        cx,cy = np.clip([cx,cy],half,[width-half,height-half])
        for idx,ax in enumerate(axes[:,col]):
            im = ax.imshow(u, origin="lower", vmin=0,vmax=1, cmap=cmap, interpolation="none",
                           extent=[0,width,0,height])
            for a,color,ls in [(r,"#b23919","-"),(h,"#3d2860","--")]:
                ax.contour((np.arange(a.shape[1])+.5)*spacing[i],(np.arange(a.shape[0])+.5)*spacing[j],
                           a.astype(float), levels=[.5], colors=[color], linewidths=.85 if idx else .65, linestyles=ls)
            if idx:
                ax.set(xlim=(cx-half,cx+half),ylim=(cy-half,cy+half))
            else:
                ax.add_patch(plt.Rectangle((cx-half,cy-half),72,72,ec="#59717c",fill=False,lw=.65))
                ax.set_title(f"{'ABC'[col]}    {plane}  ·  {z}", fontsize=8.6, pad=5,weight="bold")
            ax.set_axis_off()
    bar = fig.colorbar(im,cax=fig.add_axes([.63,.059,.33,.02]),orientation="horizontal",ticks=[0,.5,1])
    bar.ax.set_title("U-W foreground fraction", fontsize=8, pad=4)
    fig.savefig(folder / "stroke_views.pdf", metadata={"CreationDate":None})
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--replay",type=Path)
    parser.add_argument("--output",type=Path,default=BASE/"paper/figures")
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    data=pd.read_csv(DATA/"scores.csv").query("seed=='avg'")
    selected=stroke_plot(data,args.output)
    if args.replay:
        spatial_plot(selected,data,args.output,args.replay)

