"""Summaries of observed trials only. All durations are milliseconds."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


def rows(file):
    return [json.loads(line) for line in Path(file).read_text().splitlines()]


def summarize(root):
    table = pd.DataFrame(rows(root / "test.jsonl"))
    result = []
    for (task, name), g in table.groupby(["task", "name"]):
        successful = g.status.eq("COMPLETED")
        correct = g.correct & successful
        duration = g.ms.sum() / 1000
        result.append(
            dict(
                task=task,
                name=name,
                runs=len(g),
                cases=int(g["case"].nunique()),
                success=float(correct.mean()),
                completion=float(successful.mean()),
                mean_ms=float(g.ms.mean()),
                p50_ms=float(g.ms.median()),
                p95_ms=float(g.ms.quantile(0.95)),
                p99_ms=float(g.ms.quantile(0.99)) if len(g) >= 100 else None,
                allocated_MiB=float(g.peak.max() / 2**20),
                mean_tokens=float(g.actual.mean()),
                calls=float(g.calls.mean()),
                tokens_per_second=float(g.actual[successful].sum() / duration),
                requests_per_second=float(successful.sum() / duration),
                qualified_per_second=float(correct.sum() / duration),
                calls_per_correct=float(g.calls.sum() / correct.sum())
                if correct.any()
                else None,
            )
        )
    return result


def queues(raw):
    data = []
    for file in sorted(raw.glob("trial-*.json")):
        t = json.loads(file.read_text())
        ok = [r["metrics"] for r in t["rows"] if r["status"] == "COMPLETED"]
        waits = [r["wait_ms"] for r in ok]
        times = [r["total_ms"] for r in ok]
        data.append(
            dict(
                mode=t["mode"],
                rate=t["rate"],
                rep=t["rep"],
                completed=len(ok),
                attempts=len(t["rows"]),
                rps=len(ok) / t["duration"],
                deadline_fraction=len(ok) / len(t["rows"]),
                wait_ms=np.mean(waits) if waits else None,
                p50=np.median(times) if times else None,
                p95=np.percentile(times, 95) if times else None,
                utilization=np.mean([r["batch"] / 4 for r in ok]) if ok else None,
                rejected=sum(r["status"] == "REJECTED" for r in t["rows"]),
                correct=sum(r["correct"] for r in t["rows"]),
            )
        )
    return pd.DataFrame(data)


def build(root):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = Path(root)
    raw = root / "raw"
    out = root / "processed"
    figs = root / "figures"
    for p in (out, figs):
        p.mkdir(exist_ok=True)
    records = []
    for p in sorted(raw.glob("*/test.jsonl")):
        records.extend(dict(run=p.parent.name, **r) for r in summarize(p.parent))
    pd.DataFrame(records).to_csv(out / "summary.csv", index=False)
    q = queues(raw / "queue")
    q.to_csv(out / "queue.csv", index=False)
    mem = pd.DataFrame(
        json.loads(f.read_text()) for f in sorted((raw / "memory").glob("*-*-*-*.json"))
    )
    ok = mem[mem.status == "COMPLETED"].copy()
    ok["MiB"] = ok.peak / 2**20
    ok["rps"] = ok.batch * 1000 / ok.total_ms
    ok["residual"] = (ok.predicted - ok.increment) / 2**20
    ok.to_csv(out / "memory.csv", index=False)
    pilot = pd.DataFrame(rows(raw / "pilot/test.jsonl"))
    cal = pd.DataFrame(json.loads((raw / "pilot/table.json").read_text()))
    cal = cal[cal.task == "qa"]
    ab = pd.DataFrame(rows(raw / "ablation/test.jsonl"))
    ab["MiB"] = ab.peak / 2**20
    ab["refresh"] = ab.metrics.map(lambda r: r["cache_refreshes"])
    ab.groupby(["case", "name"])[
        ["ms", "MiB", "actual", "calls", "refresh"]
    ].mean().to_csv(out / "ablation.csv")
    colors = ["#00766e", "#c05a26", "#4557a6", "#72446b", "#373d46"]
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.prop_cycle": plt.cycler(color=colors),
        }
    )

    def grid(title):
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
        fig.suptitle(title, fontsize=17, fontweight="bold", ha="left", x=0.04)
        for ax in axes.flat:
            ax.grid(axis="y", alpha=0.2)
            ax.set_axisbelow(True)
        return fig, axes.flat

    def save(fig, name):
        fig.savefig(figs / (name + ".png"), dpi=145)
        plt.close(fig)

    def lines(ax, df, x, y, group, label):
        for key, g in df.groupby(group):
            s = g.groupby(x)[y].mean()
            ax.plot(s.index, s, "o-", label=f"{group} {key}")
        ax.legend(frameon=False, fontsize=8)
        ax.set(xlabel=x, ylabel=label, ylim=(0, None))

    fig, ax = grid("01   /   Allocation and admission     •     117 CUDA attempts")
    lines(ax[0], ok, "total", "MiB", "batch", "Peak allocated (MiB)")
    ax[1].scatter(ok.increment / 2**20, ok.predicted / 2**20)
    ax[1].plot([0, 1300], [0, 1300], "--", color="gray")
    ax[1].set(xlabel="Observed increment (MiB)", ylabel="Predicted increment (MiB)")
    lines(ax[2], ok, "total", "residual", "batch", "Predicted − observed (MiB)")
    rates = (
        mem.assign(reject=mem.status.eq("REJECTED"), oom=mem.reason.eq("oom"))
        .groupby("target")[["reject", "oom"]]
        .mean()
    )
    rates.plot.bar(
        ax=ax[3],
        rot=0,
        ylim=(0, 1),
        ylabel="Fraction of attempts",
        xlabel="Sequence tokens",
    )
    save(fig, "memory")
    fig, ax = grid(
        "02   /   Denoising     •     QA calibration and upstream trajectories"
    )
    for _, r in cal.iterrows():
        ax[0].scatter(r.ms, r.quality, label=r["name"])
        ax[1].scatter(r.options["steps"], r.quality)
    best = cal.sort_values("ms")
    ax[0].step(
        best.ms, best.quality.cummax(), where="post", color="grey", linestyle=":"
    )
    ax[0].legend(fontsize=7, frameon=False, ncols=2)
    ax[0].set(
        xlabel="Mean response (ms)",
        ylabel="Exact match · 2 prompts",
        ylim=(-0.05, 1.05),
    )
    ax[1].set(
        xlabel="Scheduled steps",
        ylabel="Exact match · overlapping points",
        ylim=(-0.05, 1.05),
    )
    hist = json.loads((root / "reference-mdlm.json").read_text())["rows"][0]["history"]
    ax[2].plot([x.count(151665) for x in hist], marker=".")
    ax[2].set(xlabel="MDLM step", ylabel="Unresolved tokens")
    pilot.assign(commits=pilot.length / pilot.calls).groupby(
        "name"
    ).commits.mean().plot.bar(ax=ax[3], ylabel="Canvas tokens / forward", rot=25)
    save(fig, "quality")
    fig, ax = grid("03   /   Scheduling and compute     •     exploratory trials")
    lines(
        ax[0],
        ok[ok.length == 32],
        "batch",
        "rps",
        "target",
        "Batch requests/s · two steps",
    )
    lines(ax[1], q, "rate", "p95", "mode", "Mean trial p95 (ms) · completed only")
    ax[1].set_xticks([4, 12], ["4/s uniform", "12/s burst"])
    lines(
        ax[2],
        ok[ok.batch == 1],
        "length",
        "total_ms",
        "target",
        "Latency (ms) · two steps",
    )
    ab[ab["name"].isin(["reference", "periodic_2", "periodic_4"])].groupby(
        ["name", "case"]
    ).ms.mean().unstack().plot.bar(
        ax=ax[3], rot=0, ylabel="End-to-end ms by refresh policy"
    )
    save(fig, "scheduling")
    fig, ax = grid("04   /   End-to-end trade-offs     •     three timing repeats")
    for i, k in enumerate(["MiB", "ms"]):
        ab.groupby(["name", "case"])[k].mean().unstack().plot.barh(
            ax=ax[i], xlabel=k, legend=i == 0
        )
    allruns = pd.DataFrame(records)
    subset = allruns[
        allruns.run.isin(["coder", "ar", "pilot", "block"])
        & allruns.name.isin(["reference", "ar", "coder"])
    ]
    for i, k in enumerate(["mean_ms", "success"]):
        subset.pivot(index="run", columns="task", values=k).plot.bar(
            ax=ax[i + 2],
            rot=0,
            ylabel=["Response (ms)", "Exact or strict JSON success"][i],
        )
    save(fig, "comparison")
