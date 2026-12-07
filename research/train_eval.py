"""Train all detectors + the ensemble on Slovak (and English) data and evaluate on Slovak.

Protocol
  train   -> fit per-detector models (stylometry LR, perplexity LR, Binoculars / Fast-DetectGPT 1-D
             logistic threshold models, e5 embedding LR / XGBoost)
  calib   -> ensemble meta-classifier (logistic regression over detector logits), fitted with 5-fold
             cross-fitting; isotonic and Platt calibration fitted on the out-of-fold meta scores
  test    -> development evaluation (all tables / figures in docs/results/dev_*)
  oog     -> generator never seen in training (Qwen2.5-7B-Instruct), evaluated against test humans
  holdout -> sealed; only read with --unseal (logged in docs/results/holdout_access.log)

Usage:
  python research/train_eval.py --lm-tag qwen15            # train, write weights, dev evaluation
  python research/train_eval.py --lm-tag qwen15 --unseal   # one-time sealed holdout evaluation
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aitd.detectors.perplexity import FEATURES as PPL_FEATURES  # noqa: E402
from aitd.ensemble import logit  # noqa: E402
from aitd.features.stylometry import FEATURES as STY_FEATURES  # noqa: E402
from aitd.linear import LinearModel, fit_calibrator, fit_linear  # noqa: E402
from research.metrics import metrics_with_ci, reliability_svg  # noqa: E402

FEAT = ROOT / "data" / "features"
RES = ROOT / "docs" / "results"
FIG = ROOT / "docs" / "figures"
W = ROOT / "aitd" / "weights"
DETS = ["xlmr_classifier", "stylometry", "perplexity", "binoculars", "fast_detectgpt", "embedding"]


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


class Data:
    def __init__(self, lm_tag: str, extra: list[str]):
        rows = jl(ROOT / "data/dataset.jsonl")
        for e in extra:
            if (ROOT / e).exists():
                for r in jl(ROOT / e):
                    r["split"] = "para"
                    rows.append(r)
        sty = {r["id"]: r for r in jl(FEAT / "stylometry.jsonl")} if (FEAT / "stylometry.jsonl").exists() else {}
        lmp = FEAT / f"lm_{lm_tag}.jsonl"
        lmf = {r["id"]: r for r in jl(lmp)} if lmp.exists() else {}
        e = np.load(FEAT / "emb_e5.npz") if (FEAT / "emb_e5.npz").exists() else None
        emb = {i: v for i, v in zip(e["ids"], e["X"])} if e is not None else {}
        self.rows = [r for r in rows if r["id"] in sty and r["id"] in emb]
        self.has_lm = np.array([r["id"] in lmf for r in self.rows])
        self.sty = np.array([[sty[r["id"]][f] for f in STY_FEATURES] for r in self.rows], dtype=float)
        self.ppl = np.array([[lmf[r["id"]][f] if r["id"] in lmf else np.nan for f in PPL_FEATURES] for r in self.rows], dtype=float)
        self.bino = np.array([[lmf[r["id"]]["binoculars"] if r["id"] in lmf else np.nan] for r in self.rows])
        self.fdg_ref = np.array([[lmf[r["id"]]["fdg_ref"] if r["id"] in lmf else np.nan] for r in self.rows])
        self.fdg_self = np.array([[lmf[r["id"]]["fdg_self"] if r["id"] in lmf else np.nan] for r in self.rows])
        self.sent_nll = [lmf[r["id"]].get("sent_nll", []) if r["id"] in lmf else [] for r in self.rows]
        self.emb = np.array([emb[r["id"]] for r in self.rows])
        xp = FEAT / "xlmr_preds.jsonl"
        xl = {r["id"]: r["p"] for r in jl(xp)} if xp.exists() else {}
        self.has_xlmr = bool(xl)
        self.xlmr = np.array([[logit(xl[r["id"]]) if r["id"] in xl else np.nan] for r in self.rows])
        self.domain = np.array([r.get("domain", r["source"]) for r in self.rows])
        self.fam = np.array([r.get("gen_family", r["generator"]) for r in self.rows])
        self.y = np.array([r["label"] for r in self.rows])
        self.split = np.array([r["split"] for r in self.rows])
        self.lang = np.array([r["lang"] for r in self.rows])
        self.gen = np.array([r["generator"] for r in self.rows])
        self.src = np.array([r["source"] for r in self.rows])
        self.topic = np.array([r["topic_id"] for r in self.rows])
        self.nw = np.array([r.get("n_words", 0) for r in self.rows])
        self.ids = np.array([r["id"] for r in self.rows])

    def mask(self, splits=None, lang=None, extra=None):
        m = np.ones(len(self.rows), bool)
        if splits:
            m &= np.isin(self.split, splits)
        if lang:
            m &= self.lang == lang
        if extra is not None:
            m &= extra
        return m


def choose_c(X, y, groups, grid=(0.01, 0.1, 1.0, 10.0)):
    best, bc = -1, 1.0
    k = min(5, len(set(groups)))
    for c in grid:
        aucs = []
        for tr, va in GroupKFold(k).split(X, y, groups):
            if len(set(y[va])) < 2:
                continue
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
            m = LogisticRegression(C=c, max_iter=5000).fit((X[tr] - mu) / sd, y[tr])
            aucs.append(roc_auc_score(y[va], m.decision_function((X[va] - mu) / sd)))
        if np.mean(aucs) > best:
            best, bc = float(np.mean(aucs)), c
    return bc, best


class Trained:
    """All detector models + ensemble trained on a given train/calib mask."""

    def __init__(self, D: Data, tr: np.ndarray, ca: np.ndarray, fdg_key: str = "fdg_ref", use_xgb: bool = False,
                 with_xlmr: bool = False):
        self.D, self.fdg_key = D, fdg_key
        g = D.topic
        trl = tr & D.has_lm
        self.models: dict[str, LinearModel] = {}
        c, _ = choose_c(D.sty[tr], D.y[tr], g[tr])
        self.models["stylometry"] = fit_linear(D.sty[tr], D.y[tr], STY_FEATURES, C=c, meta={"C": c})
        if trl.sum() > 20:
            c, _ = choose_c(D.ppl[trl], D.y[trl], g[trl])
            self.models["perplexity"] = fit_linear(D.ppl[trl], D.y[trl], PPL_FEATURES, C=c, meta={"C": c})
            self.models["binoculars"] = fit_linear(D.bino[trl], D.y[trl], ["binoculars"], C=100.0)
            self.models["fast_detectgpt"] = fit_linear(getattr(D, fdg_key)[trl], D.y[trl], [fdg_key], C=100.0)
        c, cv = choose_c(D.emb[tr], D.y[tr], g[tr], grid=(0.1, 1.0, 10.0))
        self.models["embedding"] = fit_linear(D.emb[tr], D.y[tr], [f"e{i}" for i in range(D.emb.shape[1])], C=c,
                                              meta={"C": c, "cv_auroc": cv})
        if with_xlmr and D.has_xlmr:
            # XLM-R is fine-tuned on the train split; its probabilities enter as logit features and are
            # weighted / calibrated only on the calib split (no refit on train predictions).
            self.models["xlmr_classifier"] = LinearModel(["xlmr_logit"], [0.0], [1.0], [1.0], 0.0)
        self.xgb = None
        if use_xgb:
            import xgboost as xgb

            self.xgb = xgb.XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                                         colsample_bytree=0.5, eval_metric="logloss").fit(D.emb[tr], D.y[tr])
        self.dets = [d for d in DETS if d in self.models]
        # ensemble on calib (cross-fitted)
        P = self.det_probs(ca)
        Z = np.array([[logit(P[d][i]) for d in self.dets] for i in range(ca.sum())])
        yc = D.y[ca]
        oof = np.zeros(len(yc))
        gk = GroupKFold(min(5, len(set(g[ca]))))
        for a, b in gk.split(Z, yc, g[ca]):
            m = fit_linear(Z[a], yc[a], self.dets, C=1.0)
            oof[b] = [m.predict_proba(list(z)) for z in Z[b]]
        self.ens = fit_linear(Z, yc, self.dets, C=1.0)
        self.oof, self.yc = oof, yc
        self.iso = fit_calibrator(oof, yc, "isotonic")
        self.platt = fit_calibrator(oof, yc, "platt")
        self.ens.calibrator = self.iso

    def det_probs(self, m: np.ndarray) -> dict[str, np.ndarray]:
        D = self.D
        src = {"xlmr_classifier": D.xlmr, "stylometry": D.sty, "perplexity": D.ppl, "binoculars": D.bino, "fast_detectgpt": getattr(D, self.fdg_key),
               "embedding": D.emb}
        out = {}
        for d in self.dets:
            X = src[d][m]
            out[d] = np.array([self.models[d].predict_proba(list(x)) for x in X])
        if self.xgb is not None:
            out["embedding_xgb"] = self.xgb.predict_proba(D.emb[m])[:, 1]
        return out

    def ensemble_probs(self, m: np.ndarray, calibrator: str = "isotonic") -> np.ndarray:
        P = self.det_probs(m)
        Z = np.array([[logit(P[d][i]) for d in self.dets] for i in range(m.sum())])
        raw = np.array([self.ens.decision(list(z)) for z in Z])
        from aitd.linear import _sigmoid

        p = np.array([_sigmoid(v) for v in raw])
        cal = {"isotonic": self.iso, "platt": self.platt}.get(calibrator)
        return np.array([cal(v) for v in p]) if cal else p


def eval_block(T: Trained, m: np.ndarray, n_boot: int, with_dets: bool = True) -> dict:
    D = T.D
    out = {}
    if with_dets:
        for d, p in T.det_probs(m).items():
            out[d] = metrics_with_ci(D.y[m], p, groups=D.topic[m], n_boot=n_boot)
    out["ensemble_uncalibrated"] = metrics_with_ci(D.y[m], T.ensemble_probs(m, "none"), groups=D.topic[m], n_boot=n_boot)
    out["ensemble_platt"] = metrics_with_ci(D.y[m], T.ensemble_probs(m, "platt"), groups=D.topic[m], n_boot=n_boot)
    out["ensemble_isotonic"] = metrics_with_ci(D.y[m], T.ensemble_probs(m, "isotonic"), groups=D.topic[m], n_boot=n_boot)
    return out


def write_weights(T: Trained, lang: str, meta: dict):
    W.mkdir(parents=True, exist_ok=True)
    D = T.D
    for d in T.dets:
        if d == "xlmr_classifier":
            continue  # its calibration lives next to the fine-tuned weights (aitd_calibration.json)
        payload = {"model": T.models[d].to_dict(), "meta": meta}
        if d == "perplexity":
            tr = meta["_train_mask"]
            h = np.concatenate([D.sent_nll[i] for i in np.where(tr & (D.y == 0))[0]] or [[0]])
            a = np.concatenate([D.sent_nll[i] for i in np.where(tr & (D.y == 1))[0]] or [[0]])
            payload["span"] = {"center": float((np.median(h) + np.median(a)) / 2),
                               "scale": float(np.sqrt((h.var() + a.var()) / 2) or 1.0)}
        payload["meta"] = {k: v for k, v in meta.items() if not k.startswith("_")}
        (W / f"{d}.{lang}.json").write_text(json.dumps(payload, indent=None, separators=(",", ":")), encoding="utf-8")
    ens = {"detectors": T.dets, "model": T.ens.to_dict(), "meta": {k: v for k, v in meta.items() if not k.startswith("_")}}
    name = "ensemble_xlmr" if "xlmr_classifier" in T.dets else "ensemble"
    (W / f"{name}.{lang}.json").write_text(json.dumps(ens, indent=1), encoding="utf-8")


def fmt(m: dict, k: str) -> str:
    v = m.get(k)
    ci = m.get("ci95", {}).get(k)
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    return f"{v:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else f"{v:.3f}"


def table(block: dict, title: str) -> str:
    lines = [f"### {title}", "", "| Method | n (AI/human) | AUROC [95% CI] | TPR@1%FPR [95% CI] | F1@0.5 [95% CI] | FPR@0.5 [95% CI] | FPR@0.65 | ECE [95% CI] | P@0.5 | R@0.5 | uncertain share |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, m in block.items():
        lines.append(f"| {name} | {m['n_ai']}/{m['n_human']} | {fmt(m, 'auroc')} | {fmt(m, 'tpr@1%fpr')} | {fmt(m, 'f1@0.5')} | "
                     f"{fmt(m, 'fpr@0.5')} | {fmt(m, 'fpr@0.65')} | {fmt(m, 'ece')} | {m['precision@0.5']:.3f} | "
                     f"{m['recall@0.5']:.3f} | {m['uncertain_share']:.3f} |")
    return "\n".join(lines) + "\n"


def domain_mask(D: Data, base: np.ndarray, d: str) -> np.ndarray:
    """Texts of domain d; AI-only domains (science) are paired with all human texts of the base set."""
    m = base & (D.domain == d)
    if len(set(D.y[m])) < 2:
        m = m | (base & (D.y == 0))
    return m


def per_group(T: Trained, base: np.ndarray, n_boot: int) -> dict:
    D = T.D
    out = {"by_domain": {}, "by_generator_family": {}}
    for d in sorted(set(D.domain[base])):
        m = domain_mask(D, base, d)
        if len(set(D.y[m])) == 2:
            out["by_domain"][d] = eval_block(T, m, n_boot)
    for g in sorted(set(D.fam[base & (D.y == 1)])):
        m = base & ((D.y == 0) | (D.fam == g))
        out["by_generator_family"][g] = eval_block(T, m, n_boot)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lm-tag", default="qwen15")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--unseal", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args()
    D = Data(a.lm_tag, ["data/raw/para_attack.jsonl"])
    RES.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    sk_tr, sk_ca = D.mask(["train"], "sk"), D.mask(["calib"], "sk")
    trl = sk_tr & D.has_lm
    fdg_auc = {k: float(roc_auc_score(D.y[trl], getattr(D, k)[trl, 0])) for k in ("fdg_ref", "fdg_self")} if trl.sum() else {}
    fdg_key = max(fdg_auc, key=fdg_auc.get) if fdg_auc else "fdg_ref"
    T0 = Trained(D, sk_tr, sk_ca, fdg_key=fdg_key, use_xgb=True)                     # without XLM-R
    T = Trained(D, sk_tr, sk_ca, fdg_key=fdg_key, with_xlmr=True) if D.has_xlmr else T0   # main (with XLM-R)
    meta = {"trained": dt.date.today().isoformat(), "lm_tag": a.lm_tag, "n_train": int(sk_tr.sum()),
            "n_calib": int(sk_ca.sum()), "fdg_key": fdg_key, "_train_mask": sk_tr}
    te = D.mask(["test"], "sk")

    if a.unseal:
        log = RES / "holdout_access.log"
        if log.exists() and not a.force:
            sys.exit("holdout already unsealed once; see docs/results/holdout_access.log (use --force to override)")
        ho = D.mask(["holdout"], "sk")
        res = {"n_holdout": int(ho.sum()), "holdout": eval_block(T, ho, a.n_boot), **per_group(T, ho, 500)}
        if D.mask(["oog"], "sk").sum():
            res["oog_vs_holdout_humans"] = eval_block(T, D.mask(["oog"], "sk") | (ho & (D.y == 0)), a.n_boot)
        with open(log, "a") as f:
            f.write(f"{dt.datetime.now().isoformat()} unsealed holdout n={int(ho.sum())} lm_tag={a.lm_tag}\n")
        (RES / "holdout_results.json").write_text(json.dumps(res, indent=1, default=float))
        md = ["# Sealed holdout results (Slovak)", "", "Evaluated once; see holdout_access.log.", "",
              table(res["holdout"], f"Holdout, all domains (n={int(ho.sum())})")]
        for d, b in res["by_domain"].items():
            md.append(table(b, f"Holdout: domain {d}"))
        for g, b in res["by_generator_family"].items():
            md.append(table(b, f"Holdout: human vs generator family {g}"))
        if "oog_vs_holdout_humans" in res:
            md.append(table(res["oog_vs_holdout_humans"], "Out-of-generator vs holdout humans"))
        (RES / "holdout_results.md").write_text("\n".join(md))
        p = T.ensemble_probs(ho)
        (FIG / "reliability_holdout_ensemble.svg").write_text(reliability_svg(D.y[ho], p, "Holdout: ensemble (isotonic)"))
        print("\n".join(md[:6]))
        return

    if not a.no_write:
        write_weights(T0, "sk", meta)
        if T is not T0:
            write_weights(T, "sk", meta)
        en_tr, en_ca = D.mask(["train"], "en"), D.mask(["calib"], "en")
        if en_tr.sum() > 50 and en_ca.sum() > 20:
            T_en = Trained(D, en_tr, en_ca, fdg_key=fdg_key)
            write_weights(T_en, "en", {**meta, "n_train": int(en_tr.sum()), "n_calib": int(en_ca.sum()), "_train_mask": en_tr})
    res: dict = {"meta": {k: v for k, v in meta.items() if not k.startswith("_")}, "fdg_train_auroc": fdg_auc}
    res["test"] = eval_block(T, te, a.n_boot)
    res["test_without_xlmr"] = {"ensemble_isotonic": eval_block(T0, te, a.n_boot, with_dets=False)["ensemble_isotonic"]}
    res.update({f"test_{k}": v for k, v in per_group(T, te, 300).items()})
    res["test_by_length"] = {}
    for lo, hi in ((0, 150), (150, 250), (250, 10_000)):
        m = te & (D.nw >= lo) & (D.nw < hi)
        if len(set(D.y[m])) == 2:
            res["test_by_length"][f"{lo}-{hi}"] = eval_block(T, m, 300, with_dets=False)
    if D.mask(["oog"], "sk").sum():
        res["oog"] = eval_block(T, D.mask(["oog"], "sk") | (te & (D.y == 0)), a.n_boot)
    # leave-one-generator-family-out / leave-one-domain-out for the classic stack (XLM-R needs its own
    # retraining per fold: research/finetune_xlmr.py --exclude-family/--exclude-domain)
    res["logo"], res["lodo"] = {}, {}
    for g in sorted(set(D.fam[sk_tr & (D.y == 1)])):
        if ((D.fam == g) & te & (D.y == 1)).sum() < 5:
            continue
        keep = ~((D.y == 1) & (D.fam == g))
        T2 = Trained(D, sk_tr & keep, sk_ca & keep, fdg_key=fdg_key)
        res["logo"][g] = eval_block(T2, te & ((D.y == 0) | (D.fam == g)), 300, with_dets=False)
    for d in sorted(set(D.domain[sk_tr])):
        keep = D.domain != d
        if len(set(D.y[sk_tr & keep])) < 2 or len(set(D.y[domain_mask(D, te, d)])) < 2:
            continue
        T2 = Trained(D, sk_tr & keep, sk_ca & keep, fdg_key=fdg_key)
        res["lodo"][d] = eval_block(T2, domain_mask(D, te, d), 300, with_dets=False)
    pm = D.mask(["para"], "sk")
    if pm.sum():
        orig_ids = {r["orig_id"] for r, mm in zip(D.rows, pm) if mm}
        om = np.isin(D.ids, list(orig_ids))
        hum = te & (D.y == 0)
        res["paraphrase"] = {"original": eval_block(T, om | hum, a.n_boot), "paraphrased": eval_block(T, pm | hum, a.n_boot),
                             "n_pairs": int(pm.sum())}
    for cal in ("none", "isotonic", "platt"):
        p = T.ensemble_probs(te, cal)
        (FIG / f"reliability_test_ensemble_{cal}.svg").write_text(reliability_svg(D.y[te], p, f"Test: ensemble ({cal})"))
    res["ensemble_coef"] = dict(zip(T.dets, T.ens.coef))
    res["split_counts"] = {f"{s}|{l}|{y}": int(((D.split == s) & (D.lang == l) & (D.y == y)).sum())
                           for s in sorted(set(D.split)) for l in ("sk", "en") for y in (0, 1)}
    (RES / "dev_results.json").write_text(json.dumps(res, indent=1, default=float))
    md = ["# Development results (Slovak test split)", "",
          f"Trained {meta['trained']}; LM features: {a.lm_tag}; Fast-DetectGPT reference chosen on train: {fdg_key} "
          f"(train AUROC {fdg_auc}).", "", "Bootstrap: 95% percentile CIs, cluster bootstrap over topics.", ""]
    md.append(table(res["test"], f"Test split, all domains (n={int(te.sum())})"))
    md.append(table(res["test_without_xlmr"], "Test split: ensemble without XLM-R"))
    for d, b in res["test_by_domain"].items():
        md.append(table(b, f"Test: domain {d}"))
    for g, b in res["test_by_generator_family"].items():
        md.append(table(b, f"Test: human vs generator family {g}"))
    for k, b in res["test_by_length"].items():
        md.append(table(b, f"Test: length {k} words"))
    if "oog" in res:
        md.append(table(res["oog"], "Out-of-generator vs test humans"))
    for g, b in res["logo"].items():
        md.append(table(b, f"Leave-one-generator-family-out (classic stack): trained without {g}, tested on {g}"))
    for d, b in res["lodo"].items():
        md.append(table(b, f"Leave-one-domain-out (classic stack): trained without {d}, tested on {d}"))
    if "paraphrase" in res:
        md.append(table(res["paraphrase"]["original"], f"Paraphrase attack: before (n_pairs={res['paraphrase']['n_pairs']})"))
        md.append(table(res["paraphrase"]["paraphrased"], "Paraphrase attack: after"))
    (RES / "dev_results.md").write_text("\n".join(md))
    print("\n".join(md[:12]))


if __name__ == "__main__":
    main()
