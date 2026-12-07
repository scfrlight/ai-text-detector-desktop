"""Evaluation metrics with bootstrap confidence intervals and reliability diagrams (SVG)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, roc_curve


def tpr_at_fpr(y, s, fpr_target=0.01) -> float:
    fpr, tpr, _ = roc_curve(y, s)
    ok = fpr <= fpr_target
    return float(tpr[ok].max()) if ok.any() else 0.0


def ece(y, p, n_bins=10) -> float:
    y, p = np.asarray(y), np.asarray(p)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def point_metrics(y, p, thresholds=(0.35, 0.5, 0.65)) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    out = {"n": int(len(y)), "n_ai": int(y.sum()), "n_human": int((1 - y).sum())}
    out["auroc"] = float(roc_auc_score(y, p)) if len(set(y)) > 1 else float("nan")
    out["tpr@1%fpr"] = tpr_at_fpr(y, p, 0.01) if len(set(y)) > 1 else float("nan")
    out["tpr@5%fpr"] = tpr_at_fpr(y, p, 0.05) if len(set(y)) > 1 else float("nan")
    out["ece"] = ece(y, p)
    for t in thresholds:
        yh = (p >= t).astype(int)
        out[f"f1@{t}"] = float(f1_score(y, yh, zero_division=0))
        out[f"precision@{t}"] = float(precision_score(y, yh, zero_division=0))
        out[f"recall@{t}"] = float(recall_score(y, yh, zero_division=0))
        out[f"fpr@{t}"] = float(((yh == 1) & (y == 0)).sum() / max(1, (y == 0).sum()))
    # three-way decision: share of texts in the uncertain zone
    out["uncertain_share"] = float(((p > 0.35) & (p < 0.65)).mean())
    return out


def bootstrap(y, p, fn, n_boot=1000, seed=0, groups=None) -> tuple[float, float, float]:
    """Percentile bootstrap CI (95%). If groups is given, resample groups (cluster bootstrap)."""
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    point = fn(y, p)
    vals = []
    if groups is not None:
        groups = np.asarray(groups)
        ug = np.unique(groups)
        gidx = {g: np.where(groups == g)[0] for g in ug}
    for _ in range(n_boot):
        if groups is None:
            idx = rng.integers(0, len(y), len(y))
        else:
            idx = np.concatenate([gidx[g] for g in rng.choice(ug, len(ug))])
        if len(set(y[idx])) < 2:
            continue
        vals.append(fn(y[idx], p[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5]) if vals else (float("nan"), float("nan"))
    return float(point), float(lo), float(hi)


def metrics_with_ci(y, p, groups=None, n_boot=1000) -> dict:
    m = point_metrics(y, p)
    ci = {}
    fns = {
        "auroc": lambda a, b: roc_auc_score(a, b),
        "tpr@1%fpr": lambda a, b: tpr_at_fpr(a, b, 0.01),
        "f1@0.5": lambda a, b: f1_score(a, (b >= 0.5).astype(int), zero_division=0),
        "fpr@0.5": lambda a, b: float(((b >= 0.5) & (a == 0)).sum() / max(1, (a == 0).sum())),
        "fpr@0.65": lambda a, b: float(((b >= 0.65) & (a == 0)).sum() / max(1, (a == 0).sum())),
        "ece": lambda a, b: ece(a, b),
    }
    if len(set(np.asarray(y))) > 1:
        for k, fn in fns.items():
            _, lo, hi = bootstrap(y, p, fn, n_boot=n_boot, groups=groups)
            ci[k] = [lo, hi]
    m["ci95"] = ci
    return m


def reliability_svg(y, p, title: str, n_bins: int = 10, size: int = 320) -> str:
    """Return a self-contained SVG reliability diagram (no binary assets in the repo)."""
    y, p = np.asarray(y), np.asarray(p)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    pad, W = 40, size
    inner = W - 2 * pad
    X = lambda v: pad + v * inner  # noqa: E731
    Y = lambda v: W - pad - v * inner  # noqa: E731
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{W + 20}" font-family="sans-serif" font-size="11">',
             f'<text x="{W / 2}" y="14" text-anchor="middle" font-size="12">{title}</text>',
             f'<rect x="{pad}" y="{pad}" width="{inner}" height="{inner}" fill="none" stroke="#999"/>',
             f'<line x1="{X(0)}" y1="{Y(0)}" x2="{X(1)}" y2="{Y(1)}" stroke="#bbb" stroke-dasharray="4"/>']
    bw = inner / n_bins
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            continue
        acc = y[m].mean()
        parts.append(f'<rect x="{X(bins[b]) + 1:.1f}" y="{Y(acc):.1f}" width="{bw - 2:.1f}" height="{Y(0) - Y(acc):.1f}" '
                     f'fill="#4a78c2" fill-opacity="0.75"><title>bin {bins[b]:.1f}-{bins[b+1]:.1f}: n={int(m.sum())}, '
                     f'frac AI={acc:.2f}</title></rect>')
        parts.append(f'<circle cx="{X(p[m].mean()):.1f}" cy="{Y(acc):.1f}" r="2.5" fill="#c0392b"/>')
    for v in (0, 0.5, 1):
        parts.append(f'<text x="{X(v)}" y="{W - pad + 14}" text-anchor="middle">{v}</text>')
        parts.append(f'<text x="{pad - 6}" y="{Y(v) + 4}" text-anchor="end">{v}</text>')
    parts.append(f'<text x="{W / 2}" y="{W - 6}" text-anchor="middle">predicted P(AI)</text>')
    parts.append(f'<text x="12" y="{W / 2}" text-anchor="middle" transform="rotate(-90 12 {W / 2})">observed fraction AI</text>')
    parts.append(f'<text x="{W / 2}" y="{W + 14}" text-anchor="middle">ECE = {ece(y, p):.3f}, n = {len(y)}</text>')
    parts.append("</svg>")
    return "\n".join(parts)
