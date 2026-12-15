"""Aggregate the private Kaggle archives without opening model pickle files or test images."""
import hashlib
import json
import zipfile
from io import BytesIO

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from guard.collect_runs import collect, locate, OUT, SEEDS, VARIANTS

LABELS = ["Nano baseline", "Small", "640 px", "No mosaic", "Class gain 1", "Focal loss", "Real only"]
AP = "metrics/mAP50-95(B)"


def export():
    collect()
    results = json.loads((OUT/"ablations.json").read_text())
    if results["missing"]:
        raise ValueError(results["missing"])
    logs, manifest = [], []
    for variant in VARIANTS:
        for seed in SEEDS:
            suffix = f"baseline-{seed}-real" if variant=="real" else f"{variant}-{seed}-mixed"
            path = locate(f"v2-{suffix}.zip")
            with zipfile.ZipFile(path) as z:
                req = json.loads(z.read("request.json"))
                args = yaml.safe_load(z.read("fit/args.yaml"))
                for k,v in req["params"].items():
                    if args[k] != v:
                        raise ValueError((path,k,args[k],v))
                data = pd.read_csv(BytesIO(z.read("fit/results.csv")))
                if not np.isfinite(data.to_numpy()).all():
                    raise ValueError(path)
                logs.append(data.assign(variant=variant,seed=seed))
                manifest.append(dict(variant=variant,archive=path.name,
                    archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    checkpoint_sha256=results["runs"][variant][str(seed)]["checkpoint_sha256"],
                    peak_epoch=int(data.loc[data[AP].idxmax(),"epoch"]),gpu=req["gpu"],
                    weights=req["weights"],synthetic=req["synthetic"],objective=req.get("objective","bce"),
                    **req["params"]))
    epochs = pd.concat(logs,ignore_index=True)
    epochs.to_csv(OUT/"training-epochs.csv",index=False)
    pd.DataFrame(manifest).to_csv(OUT/"training-manifest.csv",index=False)
    grouped = epochs.groupby(["variant","seed"])
    peak = 100*grouped[AP].max().unstack().loc[list(VARIANTS)]
    last = 100*grouped[AP].last().unstack().loc[list(VARIANTS)]
    delta = peak - peak.loc["baseline"]
    table = peak.copy()
    table.columns = [f"seed_{s}" for s in SEEDS]
    table["mean"] = peak.mean(axis=1)
    table["sd"] = peak.std(axis=1)
    table["paired_delta"] = delta.mean(axis=1)
    table["paired_sd"] = delta.std(axis=1)
    table["wins"] = (delta>0).sum(axis=1)
    table["epoch30_mean"] = last.mean(axis=1)
    table["epoch30_sd"] = last.std(axis=1)
    table["minutes"] = grouped.time.last().groupby(level=0).mean()/60
    table.to_csv(OUT/"kaggle-validation.csv",float_format="%.4f")
    print(table.round(3).to_string())
    print("Training hours",grouped.time.last().sum()/3600)
    print("Last epoch",last.round(2).to_string())
    rows = []
    for label,(_,r) in zip(LABELS,table.iterrows()):
        diff = "--" if label==LABELS[0] else f"{r.paired_delta:+.2f}"
        rows.append(f"{label} & {r.seed_17:.2f} & {r.seed_42:.2f} & {r.seed_73:.2f} & "
                    f"${r['mean']:.2f}\\pm {r.sd:.2f}$ & {diff} \\\\")
    (OUT/"training-rows.tex").write_text("\n".join(rows)+"\n\\bottomrule\n")
    plot(epochs,delta)


def plot(epochs,delta):
    fig,(ax,bx)=plt.subplots(1,2,figsize=(10.2,3.45),layout="constrained")
    for variant,color,label in [("baseline","#395c96","Nano"),("architecture","#007a68","Small"),("real","#b74d19","Nano, real only")]:
        y=epochs[epochs.variant==variant].pivot(index="epoch",columns="seed",values=AP)*100
        mean,sd=y.mean(axis=1),y.std(axis=1)
        ax.fill_between(y.index,mean-sd,mean+sd,color=color,alpha=.12)
        ax.plot(y.index,mean,color=color,label=label,lw=2)
    ax.set(xlabel="Epoch",ylabel="Validation mAP50–95 (%)",xlim=(1,30),xticks=[1,5,10,15,20,25,30])
    ax.legend(frameon=False,loc="lower right",fontsize=9)
    bx.axvline(0,color="#546070",lw=1)
    y=np.arange(6)
    for seed,color,mark,dy in zip(SEEDS,["#395c96","#007a68","#b74d19"],["o","s","^"],[-.17,0,.17]):
        bx.scatter(delta.iloc[1:][seed],y+dy,label=str(seed),color=color,marker=mark,s=33)
    bx.set(yticks=y,yticklabels=LABELS[1:],ylim=(6,-.55),xlabel="Peak change from nano (percentage points)")
    bx.legend(ncols=3,loc="lower right",frameon=False,fontsize=9)
    for panel,title in [(ax,"A    Learning curves"),(bx,"B    Paired effects by seed")]:
        panel.set_title(title,loc="left",fontsize=12,fontweight="bold")
        panel.spines[["top","right"]].set_visible(False)
        panel.grid(axis="y",color="#dedede",lw=.6)
        panel.set_axisbelow(True)
    fig.savefig(OUT/"training.png",dpi=210)
    plt.close(fig)


if __name__=="__main__":
    export()
