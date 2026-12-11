"""Render the two main-text data figures. Run with --inputs DIR and --out DIR.
DIR contains the three archived Afterthought-1 NIfTI masks and the original T1
under the filenames listed in load_case. Scores come from the companion ledgers.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import nibabel as nib
import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
CASE = "Afterthought-1"
GOLD, BLUE = "#ffc83d", "#69d9ff"
LEFT_CODES = (1002, 1003, *range(1005, 1032), 1034, 1035)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42})

def records(filename):
    with (HERE / filename).open() as file:
        return list(csv.DictReader(file))

def load_case(folder):
    descriptions = [r for r in json.loads((HERE / "headers.json").read_text()) if r["case"] == CASE]
    images = {}
    for r in descriptions:
        role = r["role"]
        filename = f"{CASE}.nii.gz" if role == "reference" else f"{role}_{CASE}.nii.gz"
        path = folder / filename
        assert hashlib.sha256(path.read_bytes()).hexdigest() == r["sha256"]
        images[role] = nib.load(path)
    path = folder / f"T1_{CASE}.nii.gz"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "36e6d708e09b5086e7f8219f508bf042255e26bc21f405c777127d77568d1db7"
    t1 = nib.load(path)
    assert t1.shape == images["reference"].shape and np.allclose(t1.affine, images["reference"].affine, rtol=0, atol=1e-4)
    return images, t1

def labels_in_plane(mask, transform, x, y, z):
    xx, yy = np.meshgrid(x, y)
    pts = np.column_stack((xx.ravel(), yy.ravel(), np.full(xx.size, z)))
    idx = np.floor(nib.affines.apply_affine(transform, pts) + 0.5).astype(int)
    valid = ((idx >= 0) & (idx < mask.shape)).all(1)
    values = np.zeros(xx.size, bool)
    values[valid] = mask[tuple(idx[valid].T)]
    return values.reshape(xx.shape)

def outline(ax, mask, x, y, color, width, style="solid"):
    """Place edges on the pixel faces, including at corners of the fine display grid."""
    h, v = x[1] - x[0], y[1] - y[0]
    r, c = np.where(mask[:, :-1] != mask[:, 1:])
    u = x[c] + h / 2
    seg_v = np.stack([np.column_stack((u, y[r] - v / 2)), np.column_stack((u, y[r] + v / 2))], axis=1)
    r, c = np.where(mask[:-1, :] != mask[1:, :])
    w = y[r] + v / 2
    seg_h = np.stack([np.column_stack((x[c] - h / 2, w)), np.column_stack((x[c] + h / 2, w))], axis=1)
    ax.add_collection(LineCollection(np.concatenate((seg_v, seg_h)), colors=color, linewidths=width, linestyles=style))

def oblique(folder, output):
    images, image = load_case(folder)
    ref = images["reference"]
    manual = np.isin(np.asanyarray(ref.dataobj), LEFT_CODES)
    pred = images["fastsurfer-vinn"]
    mask = np.asanyarray(pred.dataobj) == 3
    transform = np.linalg.solve(pred.affine, ref.affine)
    # Choose the median foreground slice and the 13-by-13 patch with most
    # manual label transitions. Neither predictions nor Dice enter selection.
    z = int(np.median(np.where(manual)[2]))
    plane = manual[:, :, z].T
    bg = np.asanyarray(image.dataobj[:, :, z]).T
    edge = (plane != np.roll(plane, 1, 0)).astype(int) + (plane != np.roll(plane, 1, 1))
    density = ndimage.convolve(edge, np.ones((13, 13), dtype=int), mode="constant")
    cy, cx = np.unravel_index(np.argmax(density), density.shape)
    half = 6
    xx, yy = np.arange(cx-half,cx+half+1), np.arange(cy-half,cy+half+1)
    view = (xx[0]-.5, xx[-1]+.5, yy[0]-.5, yy[-1]+.5)
    fine_x = view[0] + (np.arange(len(xx)*32)+.5)/32
    fine_y = view[2] + (np.arange(len(yy)*32)+.5)/32
    full_x, full_y = np.arange(plane.shape[1]), np.arange(plane.shape[0])
    sampled = labels_in_plane(mask, transform, xx, yy, z)
    native = labels_in_plane(mask, transform, fine_x, fine_y, z)
    contrast = np.percentile(bg[plane], [1,99])
    fig, axes = plt.subplots(1,3,figsize=(8.35,3.58),gridspec_kw={"width_ratios":[.98,1,1]})
    fig.subplots_adjust(left=.02,right=.99,top=.84,bottom=.17,wspace=.09)
    for ax,title in zip(axes,["A   Left cortex","B   Native FastSurfer cells","C   Reference-center labels"]):
        ax.set_title(title,loc="left",fontsize=9.9,fontweight="bold",pad=6)
        ax.imshow(bg,origin="lower",cmap="gray",vmin=contrast[0],vmax=contrast[1],interpolation="nearest")
        ax.set_aspect("equal")
        ax.set_axis_off()
    yfg,xfg=np.where(plane)
    axes[0].set_xlim(xfg.min()-6,xfg.max()+6)
    axes[0].set_ylim(yfg.min()-5,yfg.max()+5)
    outline(axes[0],plane,full_x,full_y,GOLD,.38)
    for border, width in [("black", 3.2), ("#d2ff60", 1.55)]:
        axes[0].add_patch(Rectangle((view[0],view[2]),len(xx),len(yy),fill=False,edgecolor=border,lw=width))
    for ax in axes[1:]:
        ax.set_xlim(*view[:2])
        ax.set_ylim(*view[2:])
    manual_crop = plane[np.ix_(yy,xx)]
    for ax, p, x, y in [(axes[1],native,fine_x,fine_y),(axes[2],sampled,xx,yy)]:
        outline(ax,manual_crop,xx,yy,GOLD,2.35)
        outline(ax,p,x,y,BLUE,1.25)
    px,py=np.meshgrid(xx,yy)
    axes[2].scatter(px.ravel(),py.ravel(),s=1.6,color="white",alpha=.8)
    axes[0].text(.06,.06,"5 mm",transform=axes[0].transAxes,color="white",fontsize=8,
                 bbox={"facecolor":"black","alpha":.7,"edgecolor":"none","pad":1})
    barx=xfg.min()+1; bary=yfg.min()+.2
    axes[0].plot([barx,barx+5/np.linalg.norm(ref.affine[:3,0])],[bary,bary],color="white",lw=2)
    fig.legend(handles=[Line2D([],[],color=GOLD,lw=3,label="Manual cortex"),
                        Line2D([],[],color=BLUE,lw=2,label="FastSurferVINN"),
                        Line2D([],[],ls="",marker=".",color="#555555",label="Reference voxel centers (C)")],
               loc="lower center",bbox_to_anchor=(.5,.012),ncol=3,frameon=False,fontsize=9)
    fig.savefig(output/"oblique_contours.pdf",bbox_inches="tight",pad_inches=.055)
    plt.close(fig)
    print(f"Afterthought-1 left cortex, reference slice k={z}, patch i={xx[0]}..{xx[-1]}, j={yy[0]}..{yy[-1]}")

def interpolation(output):
    rows = records("interpolation_summary.csv")
    fig,ax=plt.subplots(figsize=(7.35,2.35))
    fig.subplots_adjust(left=.22,right=.91,bottom=.23,top=.95)
    for gi, (grid, col, marker) in enumerate([("2x2x2","#25718a","o"),("2x2x4","#984e2a","s")]):
        for i,method in enumerate(["nearest","probability","logit"]):
            r,=[r for r in rows if r["level"]=="volume_label" and r["family"]==grid and r["method"]==method]
            n,den=int(r["reversed_rows"]),int(r["native_eligible"])
            value=100*n/den
            y=2-i+(.105 if gi==0 else -.105)
            ax.scatter(value,y,marker=marker,color=col,s=28,label=grid.replace("x"," × ") if i==0 else None,zorder=3)
            ax.annotate(f"{value:.2f}% ({n:,})",(value,y),xytext=(6,0),textcoords="offset points",va="center",fontsize=8,color=col)
    ax.set(yticks=[2,1,0],yticklabels=["Nearest hard label","Interpolated probabilities","Interpolated logits"],ylim=(-.52,2.50),xlim=(0,21.2),xticks=range(0,21,5),xlabel="Strict reversals among eligible comparisons (%)")
    ax.spines[['top','right','left']].set_visible(False)
    ax.tick_params(axis="y",length=0)
    ax.grid(axis="x",alpha=.28)
    ax.legend(loc="upper left",ncol=2,frameon=False,bbox_to_anchor=(.61,1.13),fontsize=8)
    fig.savefig(output/"interpolation.pdf",bbox_inches="tight",pad_inches=.075)
    plt.close(fig)

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    interpolation(args.out)
    oblique(args.inputs,args.out)
