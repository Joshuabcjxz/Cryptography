"""Build the report tables and plots from raw.csv.

Usage:  python analyse.py results/run-1 "Usual machine"
Writes kem_table.md, signature_table.md, aead_table.md and
kem_plot.png, signature_plot.png, aead_plot.png into the same directory.
"""
import csv
import math
import os
import statistics
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def fmt(ms):
    """Format a time in milliseconds to 3 significant figures."""
    if ms == 0:
        return "0"
    exp = math.floor(math.log10(abs(ms)))
    dec = 2 - exp
    if dec >= 0:
        return f"{ms:.{dec}f}"
    return f"{round(ms, dec):.0f}"


def load(path):
    """Return {(part, alg, op, msg_bytes): [ns, ...]} with run 0 dropped,
    plus the algorithm order of first appearance."""
    data = defaultdict(list)
    order = defaultdict(list)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if int(row["run"]) == 0:
                continue  # warm-up
            key = (row["part"], row["algorithm"], row["operation"],
                   int(row["message_bytes"]))
            data[key].append(int(row["nanoseconds"]))
            if row["algorithm"] not in order[row["part"]]:
                order[row["part"]].append(row["algorithm"])
    return data, order


def stats_ms(ns):
    q1, _, q3 = statistics.quantiles(ns, n=4)
    return statistics.median(ns) / 1e6, (q3 - q1) / 1e6


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def bar_plot(part, ops, algs, data, title, path):
    fig, ax = plt.subplots(figsize=(11, 5))
    width = 0.8 / len(ops)
    for i, op in enumerate(ops):
        xs, ys = [], []
        for j, alg in enumerate(algs):
            ns = data.get((part, alg, op, 0))
            if ns:
                xs.append(j + (i - (len(ops) - 1) / 2) * width)
                ys.append(statistics.median(ns) / 1e6)
        ax.bar(xs, ys, width, label=op)
    ax.set_yscale("log")
    ax.set_xticks(range(len(algs)))
    ax.set_xticklabels(algs, rotation=35, ha="right")
    ax.set_xlabel("Algorithm")
    ax.set_ylabel("Median time (ms)")
    ax.set_title(title)
    ax.grid(axis="y", which="major", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def two_op_table(part, ops, algs, data):
    header = ["Algorithm"]
    for op in ops:
        header += [f"{op} median (ms)", f"{op} IQR (ms)"]
    rows = []
    for alg in algs:
        row = [alg]
        for op in ops:
            m, iqr = stats_ms(data[(part, alg, op, 0)])
            row += [fmt(m), fmt(iqr)]
        rows.append(row)
    return md_table(header, rows)


def main():
    if len(sys.argv) < 2:
        sys.exit('usage: python analyse.py <run-directory> ["label"]')
    d = sys.argv[1]
    label = sys.argv[2] if len(sys.argv) > 2 else os.path.basename(d)
    data, order = load(os.path.join(d, "raw.csv"))

    def write(name, text):
        with open(os.path.join(d, name), "w", encoding="utf-8") as f:
            f.write(text)

    # Part 2 / 3
    for part, ops, fname, title in (
            ("kem", ("keygen", "encapsulate", "decapsulate"), "kem",
             f"Key establishment: median time per operation ({label})"),
            ("signature", ("keygen", "sign", "verify"), "signature",
             f"Digital signatures: median time per operation ({label})")):
        algs = order[part]
        write(f"{fname}_table.md", two_op_table(part, ops, algs, data))
        bar_plot(part, ops, algs, data, title,
                 os.path.join(d, f"{fname}_plot.png"))

    # Part 4
    algs = order["aead"]
    sizes = sorted({k[3] for k in data if k[0] == "aead"})
    rows = []
    for alg in algs:
        for n in sizes:
            em, ei = stats_ms(data[("aead", alg, "encrypt", n)])
            dm, di = stats_ms(data[("aead", alg, "decrypt", n)])
            rows.append([alg, str(n), fmt(em), fmt(ei), fmt(dm), fmt(di)])
    write("aead_table.md", md_table(
        ["Algorithm", "Message (B)", "encrypt median (ms)", "encrypt IQR (ms)",
         "decrypt median (ms)", "decrypt IQR (ms)"], rows))

    fig, ax = plt.subplots(figsize=(8, 5))
    for alg in algs:
        ys = [statistics.median(data[("aead", alg, "encrypt", n)]) / 1e6
              for n in sizes]
        ax.plot(sizes, ys, marker="o", label=alg)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Message length (bytes)")
    ax.set_ylabel("Median encrypt time (ms)")
    ax.set_title(f"Authenticated encryption: encrypt time vs message length ({label})")
    ax.grid(which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(d, "aead_plot.png"), dpi=200)
    plt.close(fig)

    print(f"Wrote 3 tables and 3 plots to {d}")


if __name__ == "__main__":
    main()
