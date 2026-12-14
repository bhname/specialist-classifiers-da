#!/usr/bin/env python3
"""Revision analyses for MAKE round 1 (reviewer requests R1.3, R1.4, R2.2, R2.3).

Post-hoc: no retraining. Inputs per corpus (written by run_revision_checks.sh, stage base):
  <root>/<ds>/base/revision_logp.npz      base (seed ensemble) and agent log-probs on ALL DEV/TEST
                                          utterances (experiment_timing_agent.py --save-logp)
  <root>/<ds>/base/system_predictions.npz the paper's systems (used to verify the reproduction)

EXP 1  Fusion-weight selection (R1.3)
       objective  accuracy (paper) | macro_f1 | mean (0.5 acc + 0.5 macro-F1) |
                  acc_no_mf1_loss (max accuracy s.t. macro-F1 >= ensemble macro-F1 on the selection data)
       grid       paper (0 ... 1.5) | extended (0 ... 5)
       Same protocol as the paper: LOMO over DEV meetings for LOMO-DEV, all DEV -> TEST; smallest w on ties.
       Reported for the prosody AND timing agents, so the PRIMARY contrast (prosody vs timing) is re-tested
       under every selection rule.
EXP 2  Confidence-aware selective fusion (R1.4)
       gate  rule        paper target rule (short or ambiguous text)
             rule+conf   target rule AND ensemble max-probability < tau      (tau, w selected jointly on DEV)
             conf_only   ensemble max-probability < tau, any utterance       (tau, w selected jointly on DEV)
       tau grid includes "no confidence gate" for rule+conf, so the paper system is one of the candidates.
       conf_only applies the agent outside the utterances it was trained on (out of domain; reported as such).
       Diagnostics: fixes/breaks of the paper system by ensemble-confidence bin; fixed-tau curve.
EXP 3  Per-label repaired / harmed analysis of the paper system vs the seed ensemble (R2.2)
       per gold label: support, fixed, broken, net, F1 before/after, contribution to the macro-F1 change
       (= dF1 / number of labels; sums exactly to the macro-F1 change); top changed (gold, ens, final) triples.
EXP 4  Multiplicity (R2.3)
       Confirmatory family = the pre-declared contrasts {PRIMARY prosody vs timing, prosody agent vs seeds} x
       {LOMO-DEV, TEST} x {MRDA, AMI}: exact meeting-level sign-flip p, Holm over the 8 tests, and claim-level
       intersection-union p (max over the two splits, as the acceptance rule needs both) with Holm over 4 claims.
       Exploratory family = every other ensemble-based contrast in the robustness runs: Benjamini-Hochberg q.

Run from dialogue_act_memory/:
  python revision_analysis.py --root results/revision --robustness-root results/robustness --datasets mrda ami
"""
from __future__ import annotations

import argparse
import functools
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

import experiment_mrda_oracle_gap_diagnostics as g

BASE = "ensemble"
AGENTS = ("timing_agent", "prosody_agent")
PAPER_GRID = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5]           # experiment_timing_agent.py default
EXT_GRID = PAPER_GRID + [2.0, 2.5, 3.0, 4.0, 5.0]
NO_GATE = 1.01                                                     # max-probability is always < 1.01
TAUS = [NO_GATE, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5]
OBJECTIVES = ("accuracy", "macro_f1", "mean", "acc_no_mf1_loss")
CONF_BINS = [0.0, 0.5, 0.7, 0.9, 1.0 + 1e-9]
SPLITS = (("LOMO_DEV", "DEV"), ("TEST", "TEST"))


# =============================================================================
# Data
# =============================================================================

def load(d: Path):
    z = np.load(d / "revision_logp.npz", allow_pickle=False)
    labels = [str(x) for x in z["labels"]]
    S = {}
    for s in ("DEV", "TEST"):
        b = z[f"{s}__base__{BASE}"].astype(np.float64)
        pb = np.exp(b - b.max(1, keepdims=True))
        pb /= pb.sum(1, keepdims=True)                  # renormalised geometric mean of the members
        S[s] = {"y": z[f"{s}__y"].astype(np.int64), "meet": z[f"{s}__meetings"].astype(str),
                "mask": z[f"{s}__mask"].astype(bool), "base": b, "conf": pb.max(1),
                "agents": {a: z[f"{s}__agent__{BASE}__{a}"].astype(np.float64) for a in AGENTS}}
    return labels, S


def fused(base: np.ndarray, alp: np.ndarray, gate: np.ndarray, w: float) -> np.ndarray:
    """Same rule as experiment_timing_agent.fused_pred."""
    score = base.copy()
    score[gate] = base[gate] + w * alp[gate]
    return score.argmax(1)


# =============================================================================
# Selection (paper protocol: LOMO over DEV meetings; all DEV -> TEST; first max wins)
# =============================================================================

def objective_value(m: Dict[str, float], objective: str, base_mf1: float) -> float:
    if objective == "accuracy":
        return m["accuracy"]
    if objective == "macro_f1":
        return m["macro_f1"]
    if objective == "mean":
        return 0.5 * m["accuracy"] + 0.5 * m["macro_f1"]
    if objective == "acc_no_mf1_loss":
        return m["accuracy"] if m["macro_f1"] >= base_mf1 - 1e-12 else -1.0
    raise ValueError(objective)


def select(S, L, configs: Sequence[tuple], predict: Callable[[str, tuple], np.ndarray], objective: str):
    """Returns predictions {'LOMO_DEV','TEST'}, per-meeting choices, DEV->TEST choice.
    configs are ordered by preference: on ties the first is kept (paper: smallest w)."""
    P = {s: [predict(s, c) for c in configs] for s in ("DEV", "TEST")}
    y, meet = S["DEV"]["y"], S["DEV"]["meet"]
    base_pred = S["DEV"]["base"].argmax(1)

    def pick(sub: np.ndarray) -> int:
        bm = g.metrics(y[sub], base_pred[sub], L)["macro_f1"]
        vals = [objective_value(g.metrics(y[sub], p[sub], L), objective, bm) for p in P["DEV"]]
        return int(np.argmax(vals))

    lomo = np.zeros_like(y)
    chosen = {}
    for m in np.unique(meet):
        te = meet == m
        k = pick(~te)
        lomo[te] = P["DEV"][k][te]
        chosen[str(m)] = configs[k]
    k = pick(np.ones(len(y), bool))
    return {"LOMO_DEV": lomo, "TEST": P["TEST"][k]}, chosen, configs[k]


# =============================================================================
# Reporting helpers
# =============================================================================

def boot(S, L, split, a, b, n, seed):
    s = dict(SPLITS)[split]
    return g.paired_meeting_bootstrap(S[s]["y"], a, b, S[s]["meet"], L, n, seed)


def ci(r, key="delta_accuracy") -> str:
    lo, hi = r[f"{key}_ci_low"], r[f"{key}_ci_high"]
    return f"{100 * r[key]:+.2f}{'*' if lo > 0 or hi < 0 else ''} [{100 * lo:.2f}, {100 * hi:.2f}]"


def system_metrics(S, L, split, p) -> Dict[str, float]:
    s = dict(SPLITS)[split]
    m = g.metrics(S[s]["y"], p, L)
    return {"acc": round(100 * m["accuracy"], 2), "mf1": round(100 * m["macro_f1"], 2)}


def paper_system(S, agent="prosody_agent"):
    """The submitted system: target rule, accuracy objective, paper grid."""
    return select_w_only(S, agent, PAPER_GRID, "accuracy")


_L = {}


def select_w_only(S, agent, grid, objective):
    L = _L["L"]
    return select(S, L, [(w,) for w in grid],
                  lambda s, c: fused(S[s]["base"], S[s]["agents"][agent], S[s]["mask"], c[0]), objective)


def verify(S, d: Path, preds) -> None:
    f = d / "system_predictions.npz"
    if not f.exists():
        print(f"  (verification skipped: {f} missing)")
        return
    z = np.load(f, allow_pickle=True)
    for split in ("LOMO_DEV", "TEST"):
        key = f"{split}__{BASE}+prosody_agent"
        if key in z.files:
            same = float(np.mean(z[key] == preds[split]))
            print(f"  reproduction check {split}: {same:.4%} identical predictions to the paper system")
            if same < 1.0:
                print("  WARNING: not identical -> check scikit-learn version (paper: 1.9.0) and inputs")


# =============================================================================
# EXP 1
# =============================================================================

def exp1(S, L, B, seed):
    ens = {split: S[s]["base"].argmax(1) for split, s in SPLITS}
    rows, wrows = [], []
    for grid_name, grid in (("paper", PAPER_GRID), ("extended", EXT_GRID)):
        for obj in OBJECTIVES:
            res = {a: select_w_only(S, a, grid, obj) for a in AGENTS}
            for a, (pred, chosen, final) in res.items():
                lw = pd.Series([c[0] for c in chosen.values()])
                wrows.append({"grid": grid_name, "objective": obj, "agent": a, "w_DEV->TEST": final[0],
                              "LOMO_w_min": lw.min(), "LOMO_w_median": lw.median(), "LOMO_w_max": lw.max(),
                              "LOMO_at_grid_max": f"{int((lw == max(grid)).sum())}/{len(lw)}"})
            for split, _ in SPLITS:
                pp, pt = res["prosody_agent"][0][split], res["timing_agent"][0][split]
                v_ens = boot(S, L, split, ens[split], pp, B, seed)
                v_tim = boot(S, L, split, pt, pp, B, seed)
                rows.append({"grid": grid_name, "objective": obj, "split": split, **system_metrics(S, L, split, pp),
                             "w_TEST": res["prosody_agent"][2][0],
                             "agent_vs_seeds_acc": ci(v_ens), "agent_vs_seeds_mf1": ci(v_ens, "delta_macro_f1"),
                             "prosody_vs_timing_acc": ci(v_tim), "prosody_vs_timing_mf1": ci(v_tim, "delta_macro_f1")})
    return pd.DataFrame(rows), pd.DataFrame(wrows)


# =============================================================================
# EXP 2
# =============================================================================

def gate_of(S, s, kind, tau):
    if kind == "rule":
        return S[s]["mask"]
    if kind == "rule+conf":
        return S[s]["mask"] & (S[s]["conf"] < tau)
    if kind == "conf_only":
        return S[s]["conf"] < tau
    raise ValueError(kind)


def select_gate(S, L, agent, kind, objective="accuracy"):
    taus = [NO_GATE] if kind == "rule" else (TAUS if kind == "rule+conf" else TAUS[1:])
    configs = [(t, w) for t in taus for w in PAPER_GRID]           # no gate first, then smallest w
    return select(S, L, configs,
                  lambda s, c: fused(S[s]["base"], S[s]["agents"][agent], gate_of(S, s, kind, c[0]), c[1]),
                  objective)


def exp2(S, L, B, seed, paper_preds, paper_w):
    ens = {split: S[s]["base"].argmax(1) for split, s in SPLITS}
    rows = []
    for kind in ("rule", "rule+conf", "conf_only"):
        res = {a: select_gate(S, L, a, kind) for a in AGENTS}
        pp_all, chosen, final = res["prosody_agent"]
        taus = pd.Series([c[0] for c in chosen.values()])
        for split, s in SPLITS:
            pp, pt = pp_all[split], res["timing_agent"][0][split]
            v_ens = boot(S, L, split, ens[split], pp, B, seed)
            v_pap = boot(S, L, split, paper_preds[split], pp, B, seed)
            v_tim = boot(S, L, split, pt, pp, B, seed)
            n_fused = int(gate_of(S, s, kind, final[0]).sum()) if split == "TEST" else np.nan
            rows.append({"gate": kind, "split": split, **system_metrics(S, L, split, pp),
                         "tau_TEST": "none" if final[0] == NO_GATE else final[0], "w_TEST": final[1],
                         "LOMO_tau": "; ".join(f"{('none' if k == NO_GATE else k)}:{v}"
                                               for k, v in taus.value_counts().sort_index().items()),
                         "n_fused_TEST": n_fused,
                         "vs_seeds_acc": ci(v_ens), "vs_seeds_mf1": ci(v_ens, "delta_macro_f1"),
                         "vs_paper_acc": ci(v_pap), "vs_paper_mf1": ci(v_pap, "delta_macro_f1"),
                         "prosody_vs_timing_acc": ci(v_tim)})
    # diagnostic 1: where does the paper system act, by ensemble confidence (target and non-target utterances)
    bins = []
    for split, s in SPLITS:
        y, conf, mask = S[s]["y"], S[s]["conf"], S[s]["mask"]
        e, f = ens[split], paper_preds[split]
        for lo, hi in zip(CONF_BINS[:-1], CONF_BINS[1:]):
            for grp, gm in (("target", mask), ("non-target", ~mask)):
                sel = gm & (conf >= lo) & (conf < hi)
                bins.append({"split": split, "utterances": grp, "conf_bin": f"[{lo:.1f}, {min(hi, 1.0):.1f}]",
                             "n": int(sel.sum()), "ens_acc": round(100 * float(np.mean(e[sel] == y[sel])), 2) if sel.any() else np.nan,
                             "ens_errors": int(np.sum(sel & (e != y))),
                             "fixed": int(np.sum(sel & (e != y) & (f == y))), "broken": int(np.sum(sel & (e == y) & (f != y)))})
    bdf = pd.DataFrame(bins)
    bdf["net"] = bdf.fixed - bdf.broken
    # diagnostic 2: fixed tau, w = paper DEV->TEST weight (no selection; descriptive only)
    curve = []
    for split, s in SPLITS:
        y = S[s]["y"]
        for t in TAUS:
            gt = gate_of(S, s, "rule+conf", t)
            p = fused(S[s]["base"], S[s]["agents"]["prosody_agent"], gt, paper_w)
            curve.append({"split": split, "tau": "none" if t == NO_GATE else t, "w": paper_w,
                          "share_of_targets_fused": round(float(gt.sum() / max(1, S[s]["mask"].sum())), 3),
                          "dAcc_vs_seeds": round(100 * (np.mean(p == y) - np.mean(ens[split] == y)), 2),
                          "dMF1_vs_seeds": round(100 * (g.metrics(y, p, L)["macro_f1"] - g.metrics(y, ens[split], L)["macro_f1"]), 2)})
    return pd.DataFrame(rows), bdf, pd.DataFrame(curve)


# =============================================================================
# EXP 3
# =============================================================================

def exp3(S, L, labels, paper_preds):
    rows, trans = [], []
    for split, s in SPLITS:
        y, mask = S[s]["y"], S[s]["mask"]
        e, f = S[s]["base"].argmax(1), paper_preds[split]
        f1e = g.per_class_f1(g.confusion(y, e, L))
        f1f = g.per_class_f1(g.confusion(y, f, L))
        d_macro = g.metrics(y, f, L)["macro_f1"] - g.metrics(y, e, L)["macro_f1"]
        assert abs((f1f - f1e).sum() / L - d_macro) < 1e-9
        fixed, broken = (e != y) & (f == y), (e == y) & (f != y)
        for c in range(L):
            gc = y == c
            pc_e, pc_f = e == c, f == c
            rows.append({"split": split, "label": labels[c], "support": int(gc.sum()),
                         "support_target": int((gc & mask).sum()),
                         "fixed": int((gc & fixed).sum()), "broken": int((gc & broken).sum()),
                         "net": int((gc & fixed).sum() - (gc & broken).sum()),
                         "pred_ens": int(pc_e.sum()), "pred_final": int(pc_f.sum()),
                         "prec_ens": round(100 * float(np.mean(y[pc_e] == c)), 2) if pc_e.any() else np.nan,
                         "prec_final": round(100 * float(np.mean(y[pc_f] == c)), 2) if pc_f.any() else np.nan,
                         "rec_ens": round(100 * float(np.mean(e[gc] == c)), 2) if gc.any() else np.nan,
                         "rec_final": round(100 * float(np.mean(f[gc] == c)), 2) if gc.any() else np.nan,
                         "F1_ens": round(100 * f1e[c], 2), "F1_final": round(100 * f1f[c], 2),
                         "dF1": round(100 * (f1f[c] - f1e[c]), 2),
                         "contrib_macroF1_pp": 100 * (f1f[c] - f1e[c]) / L})
        ch = e != f
        tri = pd.DataFrame({"gold": [labels[i] for i in y[ch]], "ensemble": [labels[i] for i in e[ch]],
                            "final": [labels[i] for i in f[ch]]})
        tri["outcome"] = np.where(f[ch] == y[ch], "fixed", np.where(e[ch] == y[ch], "broken", "wrong->wrong"))
        t = tri.value_counts().rename("n").reset_index().head(25)
        t.insert(0, "split", split)
        trans.append(t)
        print(f"  {split}: dMacroF1 = {100 * d_macro:+.2f} pp = sum of per-label contributions; "
              f"changed {int(ch.sum())}, fixed {int(fixed.sum())}, broken {int(broken.sum())}")
    df = pd.DataFrame(rows)
    df["contrib_macroF1_pp"] = df["contrib_macroF1_pp"].round(3)
    return df, pd.concat(trans, ignore_index=True)


# =============================================================================
# EXP 4
# =============================================================================

@functools.lru_cache(maxsize=4)
def _signs(n: int) -> np.ndarray:
    bits = (np.arange(2 ** n, dtype=np.int64)[:, None] >> np.arange(n)) & 1
    return (1 - 2 * bits).astype(np.float32)


def signflip_p(y, a, b, meetings) -> Tuple[float, float, str]:
    """Exact two-sided sign-flip test of the pooled accuracy difference, meetings as units
    (identical to robustness_summary.signflip for <= 20 meetings)."""
    uniq = sorted(set(meetings.tolist()))
    d = np.array([np.sum(b[meetings == m] == y[meetings == m]) - np.sum(a[meetings == m] == y[meetings == m])
                  for m in uniq], dtype=np.float32)
    if len(uniq) > 20:
        raise ValueError("more than 20 meetings: use the random sign-flip in robustness_summary.py")
    null = _signs(len(uniq)) @ d
    return 100 * float(d.sum()) / len(y), float(np.mean(np.abs(null) >= abs(d.sum()) - 1e-6)), f"{int((d > 0).sum())}/{len(uniq)}"


def holm(p: Sequence[float]) -> np.ndarray:
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj


def bh(p: Sequence[float]) -> np.ndarray:
    p = np.asarray(p, float)
    n = len(p)
    o = np.argsort(p)
    q = np.empty_like(p)
    prev = 1.0
    for r in range(n - 1, -1, -1):
        i = o[r]
        prev = min(prev, p[i] * n / (r + 1))
        q[i] = prev
    return q


CONFIRMATORY = (("PRIMARY prosody vs timing", f"{BASE}+timing_agent", f"{BASE}+prosody_agent"),
                ("prosody agent vs seeds", BASE, f"{BASE}+prosody_agent"))


def exp4(datasets, rob_root: Path, rev_root: Path, alpha=0.05):
    conf, expl = [], []
    for ds in datasets:
        base_dir = rev_root / ds / "base"
        z = np.load(base_dir / "system_predictions.npz", allow_pickle=True)
        for name, a, b in CONFIRMATORY:
            for split in ("LOMO_DEV", "TEST"):
                dacc, p, pos = signflip_p(z[f"{split}__y"], z[f"{split}__{a}"], z[f"{split}__{b}"], z[f"{split}__meetings"])
                conf.append({"corpus": ds, "claim": name, "split": split, "dAcc": round(dacc, 2), "p": p,
                             "meetings_positive": pos})
        # exploratory: every other ensemble-based contrast of the robustness runs
        for d in sorted((rob_root / ds).glob("*")):
            cf, nf = d / "timing_agent_contrasts.csv", d / "system_predictions.npz"
            if not (cf.exists() and nf.exists()):
                continue
            c = pd.read_csv(cf)
            c = c[c.base == BASE]
            zz = np.load(nf, allow_pickle=True)
            for _, r in c.iterrows():
                if d.name == "base" and (r.control, r.treatment) in {(a, b) for _, a, b in CONFIRMATORY}:
                    continue
                ka, kb = f"{r.split}__{r.control}", f"{r.split}__{r.treatment}"
                if ka not in zz.files or kb not in zz.files:
                    continue
                dacc, p, pos = signflip_p(zz[f"{r.split}__y"], zz[ka], zz[kb], zz[f"{r.split}__meetings"])
                expl.append({"corpus": ds, "run": d.name, "contrast": r.contrast, "split": r.split,
                             "dAcc": round(dacc, 2), "p": p, "meetings_positive": pos})
    cdf = pd.DataFrame(conf)
    cdf["p_holm8"] = holm(cdf.p)
    cdf["reject_holm8"] = cdf.p_holm8 < alpha
    claims = cdf.groupby(["corpus", "claim"], sort=False).agg(p_IUT=("p", "max")).reset_index()
    claims["p_IUT_holm4"] = holm(claims.p_IUT)
    claims["accepted_after_correction"] = claims.p_IUT_holm4 < alpha
    edf = pd.DataFrame(expl)
    if not edf.empty:
        edf["q_BH"] = bh(edf.p)
        edf["p_holm"] = holm(edf.p)
    return cdf, claims, edf


# =============================================================================
# Main
# =============================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("results/revision"))
    ap.add_argument("--robustness-root", type=Path, default=Path("results/robustness"))
    ap.add_argument("--datasets", nargs="+", default=["mrda", "ami"])
    ap.add_argument("--exps", nargs="+", default=["1", "2", "3", "4"])
    ap.add_argument("--bootstrap-samples", type=int, default=1000)
    ap.add_argument("--bootstrap-seed", type=int, default=1729)
    a = ap.parse_args()
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 70, "display.max_rows", 200)
    B, seed = a.bootstrap_samples, a.bootstrap_seed

    for ds in a.datasets:
        d = a.root / ds / "base"
        labels, S = load(d)
        L = _L["L"] = len(labels)
        print(f"\n################ {ds.upper()}  ({L} labels; DEV meetings {len(np.unique(S['DEV']['meet']))}, "
              f"TEST meetings {len(np.unique(S['TEST']['meet']))}) ################")
        paper_preds, _, paper_final = paper_system(S)
        verify(S, d, paper_preds)
        paper_w = paper_final[0]
        print(f"  paper system: w(DEV->TEST) = {paper_w}")

        if "1" in a.exps:
            r, w = exp1(S, L, B, seed)
            r.to_csv(d.parent / "exp1_weight_selection.csv", index=False)
            w.to_csv(d.parent / "exp1_weights.csv", index=False)
            print("\n== EXP 1  Fusion-weight objective and grid (prosody agent on seed ensemble; dAcc/dMF1 pp [95% CI]) ==")
            print(r.to_string(index=False))
            print("\n   selected weights (LOMO = per held-out DEV meeting)")
            print(w.to_string(index=False))
        if "2" in a.exps:
            r, bins, curve = exp2(S, L, B, seed, paper_preds, paper_w)
            r.to_csv(d.parent / "exp2_confidence_gate.csv", index=False)
            bins.to_csv(d.parent / "exp2_confidence_bins.csv", index=False)
            curve.to_csv(d.parent / "exp2_fixed_tau_curve.csv", index=False)
            print("\n== EXP 2  Confidence-aware selection (tau, w jointly selected on DEV by accuracy) ==")
            print(r.to_string(index=False))
            print("\n   paper system by ensemble confidence (fixed / broken = vs seed ensemble)")
            print(bins.to_string(index=False))
            print(f"\n   fixed tau on top of the target rule, w = {paper_w} (descriptive, no selection)")
            print(curve.to_string(index=False))
        if "3" in a.exps:
            print("\n== EXP 3  Per-label repaired / harmed (paper system vs seed ensemble) ==")
            r, t = exp3(S, L, labels, paper_preds)
            r.to_csv(d.parent / "exp3_per_label.csv", index=False)
            t.to_csv(d.parent / "exp3_transitions.csv", index=False)
            for split, _ in SPLITS:
                x = r[(r.split == split) & ((r.fixed > 0) | (r.broken > 0) | (r.dF1 != 0))]
                print(f"\n   {split}: labels touched by the agent, sorted by contribution to the macro-F1 change")
                print(x.sort_values("contrib_macroF1_pp").drop(columns="split").to_string(index=False))
            print("\n   most frequent changed predictions (gold, ensemble -> final)")
            print(t.to_string(index=False))

    if "4" in a.exps:
        cdf, claims, edf = exp4(a.datasets, a.robustness_root, a.root)
        cdf.to_csv(a.root / "exp4_confirmatory.csv", index=False)
        claims.to_csv(a.root / "exp4_claims.csv", index=False)
        edf.to_csv(a.root / "exp4_exploratory.csv", index=False)
        print("\n== EXP 4  Multiplicity: confirmatory family (exact meeting sign-flip, Holm over 8 tests) ==")
        print(cdf.to_string(index=False))
        print("\n   claim level (acceptance needs both splits -> intersection-union p = max; Holm over 4 claims)")
        print(claims.to_string(index=False))
        if not edf.empty:
            print(f"\n   exploratory family: {len(edf)} contrasts; significant at p<.05 {int((edf.p < .05).sum())}, "
                  f"BH q<.05 {int((edf.q_BH < .05).sum())}, Holm<.05 {int((edf.p_holm < .05).sum())}")
            print(edf.sort_values("p").head(40).to_string(index=False))


if __name__ == "__main__":
    main()
