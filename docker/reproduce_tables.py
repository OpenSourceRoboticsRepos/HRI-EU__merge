#!/usr/bin/env python3
"""Re-run the upstream scripts/evaluate.py (unchanged logic) for every stored
method/VLM configuration and compare the numbers against Tables I-III of the
MERGE paper (arXiv:2603.18988, ICRA 2026).

The upstream script selects the configuration by editing two lines
(`model = ...`, `tolerance_s = ...`) and the scenario grouping by which
`experiments_groups = [...]` assignment comes last.  We do exactly those edits
on an in-memory copy of the script and execute it, capturing its stdout.
"""
import contextlib
import io
import os
import re
import sys

REPO = os.environ.get("MERGE_REPO", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = open(os.path.join(REPO, "scripts", "evaluate.py"), encoding="utf-8").read()
TOL = 0.0051  # paper values are rounded to 2 decimals

VLMS = {
    "GPT-4o": "gpt-4o",
    "GPT-5": "gpt-5",
    "Gemini 2.5 Flash": "gemini-2.5-flash",
    "Gemini 2.5 Flash Video": "gemini-2.5-flash-video",
}
# folder prefix per method row in the paper
METHODS = {
    "VLM-only": "{m}-0",
    "Ours": "trigger-label-full-{m}-0",
    "Ours (cropped)": "trigger-label-{m}-0",
}

# Table I: 8 scenario groups (SF 1P,2P,1P+R,2P+R | PO 2P,1P+R | HA 2P,1P+R), overall GS, runtime
T1 = {
    ("GPT-4o", "VLM-only"): [0.00, 0.29, 0.37, 0.22, 0.07, 0.22, 0.25, 0.15, 0.23, 0.66],
    ("GPT-4o", "Ours"): [0.46, 0.42, 0.48, 0.47, 0.38, 0.22, 0.44, 0.50, 0.42, 0.36],
    ("GPT-5", "VLM-only"): [0.11, 0.29, 0.32, 0.15, 0.17, 0.35, 0.38, 0.00, 0.24, 5.52],
    ("GPT-5", "Ours"): [0.46, 0.36, 0.48, 0.29, 0.42, 0.40, 0.50, 0.00, 0.38, 1.39],
    ("Gemini 2.5 Flash", "VLM-only"): [0.00, 0.19, 0.13, 0.07, 0.07, 0.07, 0.13, 0.04, 0.10, 3.23],
    ("Gemini 2.5 Flash", "Ours"): [0.53, 0.43, 0.48, 0.20, 0.22, 0.26, 0.36, 0.36, 0.35, 0.56],
    ("Gemini 2.5 Flash Video", "VLM-only"): [0.00, 0.24, 0.18, 0.10, 0.08, 0.15, 0.29, 0.17, 0.16, 2.77],
    ("Gemini 2.5 Flash Video", "Ours"): [0.45, 0.43, 0.55, 0.19, 0.45, 0.24, 0.50, 0.22, 0.39, 0.56],
}
# Table II: per-role GS (action, object, spatial, robot) for SF, PO, HA, All
T2 = {
    ("GPT-4o", "VLM-only"): [0.32, 0.49, 0.33, 0.58, 0.19, 0.25, 0.27, 0.30, 0.20, 0.36, 0.48, 0.48, 0.26, 0.41, 0.34, 0.49],
    ("GPT-4o", "Ours"): [0.64, 0.68, 0.49, 0.71, 0.36, 0.56, 0.46, 0.56, 0.46, 0.85, 0.85, 0.85, 0.56, 0.68, 0.53, 0.70],
    ("GPT-5", "VLM-only"): [0.35, 0.39, 0.46, 0.58, 0.34, 0.41, 0.34, 0.41, 0.38, 0.69, 0.85, 0.69, 0.35, 0.43, 0.47, 0.56],
    ("GPT-5", "Ours"): [0.52, 0.62, 0.65, 0.83, 0.41, 0.59, 0.47, 0.59, 0.44, 0.67, 0.67, 0.56, 0.49, 0.62, 0.62, 0.76],
    ("Gemini 2.5 Flash", "VLM-only"): [0.18, 0.21, 0.26, 0.27, 0.09, 0.11, 0.11, 0.13, 0.09, 0.17, 0.18, 0.18, 0.13, 0.17, 0.19, 0.20],
    ("Gemini 2.5 Flash", "Ours"): [0.55, 0.64, 0.60, 0.69, 0.40, 0.44, 0.52, 0.60, 0.36, 0.64, 0.64, 0.64, 0.50, 0.59, 0.58, 0.66],
    ("Gemini 2.5 Flash Video", "VLM-only"): [0.24, 0.31, 0.36, 0.40, 0.18, 0.18, 0.23, 0.25, 0.24, 0.43, 0.47, 0.47, 0.22, 0.28, 0.33, 0.36],
    ("Gemini 2.5 Flash Video", "Ours"): [0.51, 0.59, 0.55, 0.62, 0.50, 0.54, 0.54, 0.61, 0.40, 0.72, 0.72, 0.72, 0.50, 0.59, 0.56, 0.63],
}
# Table III: overall GS at delta = 1, 3, 5 s
T3 = {
    ("GPT-4o", "VLM-only"): [0.19, 0.22, 0.23], ("GPT-4o", "Ours"): [0.28, 0.39, 0.42], ("GPT-4o", "Ours (cropped)"): [0.36, 0.52, 0.56],
    ("GPT-5", "VLM-only"): [0.20, 0.23, 0.24], ("GPT-5", "Ours"): [0.27, 0.36, 0.38], ("GPT-5", "Ours (cropped)"): [0.40, 0.52, 0.53],
    ("Gemini 2.5 Flash", "VLM-only"): [0.08, 0.10, 0.10], ("Gemini 2.5 Flash", "Ours"): [0.23, 0.31, 0.35], ("Gemini 2.5 Flash", "Ours (cropped)"): [0.28, 0.39, 0.44],
    ("Gemini 2.5 Flash Video", "VLM-only"): [0.14, 0.16, 0.16], ("Gemini 2.5 Flash Video", "Ours"): [0.22, 0.34, 0.39], ("Gemini 2.5 Flash Video", "Ours (cropped)"): [0.31, 0.43, 0.46],
}


def run_upstream(model, tolerance, three_groups=False):
    src = SRC
    src = re.sub(r'^(\s*)model = "trigger-label-full-gpt-4o-0"', r'\1model = "%s"' % model, src, flags=re.M)
    src = re.sub(r'^(\s*)tolerance_s = 5\.0', r'\1tolerance_s = %r' % float(tolerance), src, flags=re.M)
    assert 'model = "%s"' % model in src and "tolerance_s = %r" % float(tolerance) in src
    if three_groups:
        # keep the first (3-scenario) grouping by renaming the second assignment
        idx = src.rfind("experiments_groups = [")
        src = src[:idx] + "_unused_groups = [" + src[idx + len("experiments_groups = ["):]
    buf = io.StringIO()
    cwd = os.getcwd()
    os.chdir(REPO)
    try:
        with contextlib.redirect_stdout(buf):
            exec(compile(src, "scripts/evaluate.py", "exec"), {"__name__": "__main__"})
    finally:
        os.chdir(cwd)
    return buf.getvalue()


def parse(out):
    groups = [float(m) for m in re.findall(r"Precision/Recall/F1 \(full\): [\d.]+ / [\d.]+ / ([\d.]+)", out)]
    full = float(re.search(r"Full F1: ([\d.]+)", out).group(1))
    roles = [float(x) for x in re.search(r"Action/Object/Spatial/Robot F1: ([\d.]+) / ([\d.]+) / ([\d.]+) / ([\d.]+)", out).groups()]
    m = re.search(r"Avg Processing Time \(per image\): ([\d.]+)s", out)
    rt = float(m.group(1)) if m else float("nan")
    last = out.strip().splitlines()[-1]
    fields = [float(x) for x in last.split(" & ")]
    return groups, full, roles, rt, fields


def cmp_row(label, got, ref):
    # NaN = value not computable from the shipped data (e.g. missing processing_time.json)
    pairs = [(g, r) for g, r in zip(got, ref) if g == g]
    diffs = [abs(g - r) for g, r in pairs]
    ok = len(got) == len(ref) and max(diffs) <= TOL
    print("%-46s %s" % (label, "MATCH" if ok else "DIFF"))
    print("   repro: " + " ".join("n/a " if v != v else "%.2f" % v for v in got))
    print("   paper: " + " ".join("%.2f" % v for v in ref))
    return ok, sum(d <= TOL for d in diffs), len(pairs)


def main():
    print("[demo] MERGE evaluation of stored VLM outputs (data/scene_*/runs) vs paper tables")
    # sanity: upstream default configuration, verbatim
    print("\n[demo] upstream scripts/evaluate.py default config (MERGE + GPT-4o, delta=5s):")
    print(run_upstream("trigger-label-full-gpt-4o-0", 5.0))

    tot_rows = ok_rows = tot_vals = ok_vals = 0
    def acc(r):
        nonlocal tot_rows, ok_rows, tot_vals, ok_vals
        tot_rows += 1; ok_rows += r[0]; ok_vals += r[1]; tot_vals += r[2]

    print("\n===== TABLE I: GS per scenario (delta=5s) + overall GS + runtime/frame =====")
    for (vlm, meth), ref in T1.items():
        g, full, roles, rt, _ = parse(run_upstream(METHODS[meth].format(m=VLMS[vlm]), 5.0))
        acc(cmp_row(f"{vlm} / {meth}", g + [full, rt], ref))

    print("\n===== TABLE II: per-role GS (action/object/spatial/robot) SF|PO|HA|All (delta=5s) =====")
    for (vlm, meth), ref in T2.items():
        _, _, _, _, fields = parse(run_upstream(METHODS[meth].format(m=VLMS[vlm]), 5.0, three_groups=True))
        acc(cmp_row(f"{vlm} / {meth}", fields, ref))

    print("\n===== TABLE III: overall GS for delta = 1s / 3s / 5s =====")
    for (vlm, meth), ref in T3.items():
        got = [parse(run_upstream(METHODS[meth].format(m=VLMS[vlm]), d))[1] for d in (1.0, 3.0, 5.0)]
        acc(cmp_row(f"{vlm} / {meth}", got, ref))

    print("\n[demo] rows matching paper (all values within rounding): %d/%d; values matching: %d/%d"
          % (ok_rows, tot_rows, ok_vals, tot_vals))
    status = "PASS" if ok_rows == tot_rows else ("PARTIAL" if ok_vals >= 0.8 * tot_vals else "FAIL")
    print("[demo] RESULT: %s" % status)
    return 0 if status != "FAIL" else 1


if __name__ == "__main__":
    sys.exit(main())
