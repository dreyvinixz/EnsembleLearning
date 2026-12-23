"""Render aggregate figures from local Mission 03 outputs."""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def draw(stage, source, destination):
    fig, ax = plt.subplots(figsize=(8.5, 4.5), layout="constrained")
    if stage == "t05":
        frame = pd.read_csv(source / "tasks.csv").query('partition == "fit"')
        frame.pivot(index="fold", columns="horizon", values="transition_rate").plot.bar(
            ax=ax, rot=0, color=["#c26439", "#518b78", "#345f85"])
        ax.set(ylabel="Fração de transições em 1 minuto", xlabel="Fit interno")
    elif stage == "t04":
        frame = pd.read_csv(source / "capacity.csv").query("heads == 1")
        ax.scatter(frame.parameters,frame.forward_mac_proxy,color="#345f85",s=50)
        for row in frame.itertuples():
            ax.annotate(row.architecture,(row.parameters,row.forward_mac_proxy),
                        xytext=(6,2),textcoords="offset points")
        ax.set(xscale="log",yscale="log",xlabel="Parâmetros treináveis",
               ylabel="MAC aproximadas por sequência")
    elif stage == "t06":
        f=pd.read_csv(source/"summary.csv").query('metric == "A"').sort_values("mean")
        delta=1000*f["mean"]
        ax.errorbar(delta,f.scenario,xerr=1000*np.vstack((f["mean"]-f.lower,f.upper-f["mean"])),
                    fmt="o",color="#345f85",capsize=3)
        ax.axvline(0,color="0.4",linewidth=1)
        ax.set(xlabel="Assimetria A × 1.000 Brier (IC t descritivo por trajetória)")
    elif stage == "t025":
        f=pd.read_csv(source/"scores.csv").query('penalty == 0.5 and scheme == "forward"')
        f.pivot(index="family",columns="period",values="rmse").plot.bar(
            ax=ax,rot=0,color=["#345f85","#c26439"])
        ax.set(ylabel="RMSE de ΔBrier",xlabel="Bloco de atributos")
    else:
        f=pd.read_csv(source/"power.csv").query(
            'rho_cross == 0.6 and sd == 0.003 and pattern == "uniform" and component_effect == 0.001 '
            'and seed_count_marginal == 0')
        for (method,rho),g in f.groupby(["method","rho"]):
            ax.plot(g.days,g.global_directional_power,marker="o",label=f"{method}, ρ={rho:g}",
                    linestyle="-" if method=="oracle" else "--")
        ax.axhline(.8,color="0.4",linewidth=1)
        ax.set(xscale="log",xlabel="Pregões (simulação AR)",ylabel="Poder direcional global")
        ax.legend(ncol=2)
    fig.savefig(destination,dpi=150)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("t05","t04","t06","t025","e013"))
    parser.add_argument("source",type=Path)
    parser.add_argument("destination",type=Path)
    args=parser.parse_args()
    draw(args.stage,args.source,args.destination)
