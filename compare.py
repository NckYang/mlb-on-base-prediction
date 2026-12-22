"""Render a benchmark snapshot and check its raw XGBoost calibration."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("folder", nargs="?", type=Path, default=Path(__file__).parent / "results")
root = parser.parse_args().folder
df = pd.read_csv(root / "model_comparison.csv").set_index("model").sort_values("training_seconds")
cal = pd.read_csv(root / "calibration_curve_data.csv").query("model == 'raw'")
ece = np.average(abs(cal.mean_predicted - cal.actual_rate), weights=cal.weight)
np.testing.assert_allclose(ece, df.loc["XGBoost", "test_ece"], atol=1e-7)
print(df.iloc[:, :8].to_string(), "Recomputed ECE", ece)
ink, teal = "#183552", "#007C72"
colors = [teal if m == "XGBoost" else ink for m in df.index]
fig, axes = plt.subplots(2, 3, figsize=(12, 5.6))
fig.subplots_adjust(left=.18, right=.98, top=.78, bottom=.13, wspace=.24, hspace=.6)
fig.text(.025,.91,"MLB  /  On-base probability", weight="bold", fontsize=19, color=ink)
fig.text(.025,.848,"2023 test set    /    201,305 plate appearances    /    97 features    /    Dots show exact values on local scales",color=ink)
for i,(ax,key,title) in enumerate(zip(axes.flat,
    ["test_brier","test_logloss","test_auc","test_ece","training_seconds","prediction_seconds"],
    ["Brier ↓","Log loss ↓","ROC AUC ↑","ECE ↓","Training (s) ↓","Prediction (s) ↓"])):
    values = df[key]
    ax.set_title(title,loc="left",color=ink,weight="bold",fontsize=11)
    for j,(val,color) in enumerate(zip(values,colors)):
        ax.axhline(j,color="#e5edf2",lw=1,zorder=0)
        ax.scatter(val,j,color=color,s=52)
        ax.annotate(f"{val:.5f}" if i<4 else f"{val:.3f}",(val,j),xytext=(8,-3),textcoords="offset points",color=color)
    ax.set_yticks(range(len(df)),df.index if i%3==0 else [])
    ax.set_ylim(len(df)-.5,-.5)
    span = values.max()-values.min()
    ax.set_xlim(values.min()-.06*span,values.max()+.55*span)
    ax.set_xticks(np.linspace(values.min(),values.max(),3))
    ax.tick_params(length=0,labelcolor=ink)
    ax.tick_params(axis="x",labelsize=8)
    ax.spines[:].set_visible(False)
fig.savefig(root/"comparison.png",dpi=160)
plt.close(fig)
fig, ax = plt.subplots(figsize=(6,4))
ax.plot([0,1],[0,1],"--",color="gray",label="Perfect calibration")
ax.plot(cal.mean_predicted,cal.actual_rate,color=teal,label=f"Raw XGBoost   ECE {ece:.5f}")
ax.scatter(cal.mean_predicted,cal.actual_rate,s=12+200*cal.weight/cal.weight.max(),color=teal)
ax.set(xlabel="Mean predicted probability",ylabel="Observed rate",title="2023  /  Marker area increases with bin weight")
ax.legend()
fig.tight_layout()
fig.savefig(root/"calibration.png",dpi=160)
