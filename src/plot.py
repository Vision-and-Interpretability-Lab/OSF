import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="results")
    parser.add_argument("--out", default="results/summary")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    files = glob.glob(os.path.join(args.input, "seed*", "frontier.csv"))
    if files:
        df = pd.concat([pd.read_csv(f) for f in files])
        lp = df[df["method"] == "lp"].copy()
        g = lp.groupby("eps_target")[["eps_actual", "utility"]].mean().reset_index()
        plt.figure()
        plt.plot(g["eps_actual"], g["utility"], marker="o", label="LP")
        fixed = df[df["method"].str.startswith("fixed")].copy()
        gf = fixed.groupby("method")[["eps_actual", "utility"]].mean().reset_index()
        plt.scatter(gf["eps_actual"], gf["utility"], s=14, label="fixed templates")
        plt.xlabel("Actual epsilon (mean over seeds)")
        plt.ylabel("Expected retained utility")
        plt.title("Privacy-utility frontier")
        plt.legend()
        plt.savefig(os.path.join(args.out, "frontier.png"), dpi=150,
                    bbox_inches="tight")
        plt.close()

    files = glob.glob(os.path.join(args.input, "seed*", "retrained_attack.csv"))
    if files:
        df = pd.concat([pd.read_csv(f) for f in files])
        g = df.groupby("policy")[["auroc", "retention"]].mean().reset_index()
        g = g.sort_values("retention")
        plt.figure()
        plt.scatter(g["retention"], g["auroc"])
        for _, row in g.iterrows():
            plt.annotate(row["policy"], (row["retention"], row["auroc"]),
                         textcoords="offset points", xytext=(4, 4), fontsize=7)
        plt.xlabel("Retention (mean over seeds)")
        plt.ylabel("Retrained mask AUROC")
        plt.title("Empirical leakage at matched retention")
        plt.savefig(os.path.join(args.out, "retrained.png"), dpi=150,
                    bbox_inches="tight")
        plt.close()

    files = glob.glob(os.path.join(args.input, "seed*", "mask_attack.csv"))
    if files:
        df = pd.concat([pd.read_csv(f) for f in files])
        g = df.groupby("features")["auroc"].mean()
        plt.figure()
        g.plot(kind="bar")
        plt.ylabel("AUROC (mean over seeds)")
        plt.title("Mask-only inference")
        plt.xticks(rotation=30, ha="right")
        plt.savefig(os.path.join(args.out, "attack.png"), dpi=150,
                    bbox_inches="tight")
        plt.close()

    files = glob.glob(os.path.join(args.input, "seed*", "longitudinal.csv"))
    if files:
        df = pd.concat([pd.read_csv(f) for f in files])
        g = df.groupby("T")[["mean_abs_lr", "bound"]].mean().reset_index()
        plt.figure()
        plt.plot(g["T"], g["mean_abs_lr"], marker="o", label="Mean |loss|")
        plt.plot(g["T"], g["bound"], marker="x", label="Bound T*eps")
        plt.xlabel("Horizon T (days)")
        plt.ylabel("Log odds change")
        plt.title("Repeated disclosures (eps=0.5)")
        plt.legend()
        plt.savefig(os.path.join(args.out, "transcript.png"), dpi=150,
                    bbox_inches="tight")
        plt.close()


if __name__ == "__main__":
    main()
