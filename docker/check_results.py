#!/usr/bin/env python3
"""Average the planner's result files and compare them with Fig. 6 of the paper.

paper_fig6.csv holds the curves of Fig. 6, read from the vector graphics of arXiv 2412.10515v1.
The first 30 values of each run are used, as in the figure.

Pass criterion for OSAMCEP without segmentation noise, fixed before the first run:
  1. mean surface coverage at the last view within 0.05 of the paper (0.996);
  2. mean entropy at the last view within 20 % of the paper (142.5 Sh);
  3. mean coverage reaches 80 % within 2 views of the paper (view 5, the start view being 0).
"""
import argparse
import csv
import os
import sys

import numpy as np

VIEWS = 30


def first_view(curve, level=0.8):
    """Return the first view at which the curve reaches the level, or None."""
    hits = np.flatnonzero(curve >= level)
    return int(hits[0]) if len(hits) else None


def load_paper(path, segmentation):
    """Return {(metric, quantity): curve} for one segmentation setting."""
    with open(path, newline="") as handle:
        return {(r["metric"], r["quantity"]): np.array([float(r["v%d" % i]) for i in range(VIEWS)])
                for r in csv.DictReader(handle) if r["segmentation"] == segmentation}


def load_runs(folder, prefix, plants, poses, method):
    """Return the runs of one metric as an array (runs, views), and the missing run names."""
    runs, missing = [], []
    for plant in plants:
        for pose in poses:
            name = "%s_plant%s_pose%s_%s.txt" % (prefix, plant, pose, method)
            path = os.path.join(folder, name)
            values = np.atleast_1d(np.loadtxt(path)) if os.path.exists(path) else np.array([])
            if len(values) < VIEWS:
                missing.append("%s (%d views)" % (name, len(values)))
            else:
                runs.append(values[:VIEWS])
    return np.array(runs), missing


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--plants", default="3,4,5,6,7,8")
    parser.add_argument("--methods", default="OSAMCEP")
    parser.add_argument("--poses", default="0")
    parser.add_argument("--noise", default="false")
    args = parser.parse_args()
    noisy = args.noise.lower() == "true"
    plants, poses = args.plants.split(","), args.poses.split(",")
    here = os.path.dirname(os.path.abspath(__file__))
    paper = load_paper(os.path.join(here, "paper_fig6.csv"), "noisy" if noisy else "clean")

    complete, passed = True, None
    for method in args.methods.split(","):
        cover, missing = load_runs(args.folder, "surface_coverage", plants, poses, method)
        entropy, _ = load_runs(args.folder, "entropy", plants, poses, method)
        if missing:
            complete = False
            print("[demo] incomplete: " + ", ".join(missing))
        if not len(cover):
            continue
        sc, ent = cover.mean(axis=0), entropy.mean(axis=0)
        p_sc, p_ent = paper[(method, "coverage")], paper[(method, "entropy")]
        print("[demo] %s, %s segmentation, mean of %d runs (paper: 60 runs)" % (
            method, "noisy" if noisy else "clean", len(cover)))
        print("[demo]   view             " + "".join("%8d" % v for v in (0, 5, 10, 15, 20, 29)))
        for label, ours, theirs, fmt in (("coverage", sc, p_sc, "%8.3f"), ("entropy ", ent, p_ent, "%8.1f")):
            for who, curve in (("ours ", ours), ("paper", theirs)):
                print("[demo]   %s %s   " % (label, who) + "".join(fmt % curve[v] for v in (0, 5, 10, 15, 20, 29)))
        stuck = int(np.sum(cover[:, -1] < 0.5))
        if stuck:
            print("[demo]   note: %d run(s) ended below 50 %% coverage; they count in the means" % stuck)
        print("[demo]   first view with 80 %% mean coverage: ours %s, paper %s" % (first_view(sc), first_view(p_sc)))
        if method == "OSAMCEP" and not noisy:
            reached = first_view(sc)
            checks = [abs(sc[-1] - p_sc[-1]) <= 0.05,
                      abs(ent[-1] - p_ent[-1]) <= 0.2 * p_ent[-1],
                      reached is not None and abs(reached - first_view(p_sc)) <= 2]
            print("[demo]   checks (coverage, entropy, views to 80 %%): %s" % checks)
            passed = all(checks)

    if passed is None:
        print("[demo] RESULT: %s (no pass criterion for this setting)" % ("DONE" if complete else "INCOMPLETE"))
        return 0 if complete else 1
    print("[demo] RESULT: %s" % ("PASS" if passed and complete else "FAIL"))
    return 0 if passed and complete else 1


if __name__ == "__main__":
    sys.exit(main())
