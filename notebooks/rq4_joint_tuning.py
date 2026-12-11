"""RQ4, Workflow A: joint tuning of (q, configuration) on the validation angle error C(theta).

Used by rq4_joint_tuning_angle.ipynb, and runnable from the command line so that long fits
can run in parallel and resume from the cache:

    python notebooks/rq4_joint_tuning.py                    # every method, all cores but one
    python notebooks/rq4_joint_tuning.py le umap --workers 6

For each split, every candidate of METHOD is fitted once on the 2,000 clean training images and
the detector (sum over a form of -log r_5) is run in its embedding on the validation forms
(seeds 3000+s for the angles, 4000+s for the noise) at sigma in {0, 0.2, 0.4, 0.6}. For each
(split, method, configuration, sigma) the cache keeps, for every q served by that fit, the form
scores S_b(psi) (41 angles x 100 forms) and the true form angles; nothing else is needed for
C(theta). Spectral embeddings are nested, so one fit at the largest q serves every q.
"""
from __future__ import annotations

import json, sys, time, types, inspect, itertools
from pathlib import Path

import numpy as np
from sklearn.metrics.pairwise import euclidean_distances

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nldr.data import load_mnist, make_splits          # noqa: E402
import nldr.rotation_models as rm                       # noqa: E402
from nldr.rotation_models import render                 # noqa: E402

OUT = ROOT / "results" / "rq4_joint_tuning_angle"
CACHE = OUT / "cache"
SPLITS = [0, 1, 2, 3, 4]; W = 30.0; FORM = 20; K = 5; TOL = 0.5
GRID = np.arange(-40.0, 40.0 + 1e-9, 2.0); SIGMAS = [0.0, 0.2, 0.4, 0.6]

# ---------------------------------------------------------------------------- search space
QGRID = {"pca": [2, 3, 5, 10, 20, 50, 100], "kpca": [2, 3, 5, 10, 20, 50, 100],
         "le": [2, 3, 5, 10, 20], "umap": [2, 3, 5, 10, 20], "ae": [8, 16, 32, 64]}
NESTED = {"pca", "kpca", "le"}
AE_ALL = [dict(q=q, act=a, wd=w, hidden=h) for q in QGRID["ae"] for a in ("relu", "tanh")
          for w in (0.0, 1e-4, 1e-3) for h in ((512, 256), (256, 128))]          # 48 combinations
AE_DRAW = [AE_ALL[i] for i in sorted(np.random.default_rng(0).choice(len(AE_ALL), 20, replace=False))]
CONFIGS = {
    "pca": [{}],
    "kpca": [{"kernel": "rbf", "sigma_factor": c} for c in (1.0, 3.0, 10.0)]
            + [{"kernel": "poly", "degree": p} for p in (2, 3, 5)],
    "le": [{"n_neighbors": k, "weighting": w} for w in ("binary", "gaussian") for k in (12, 20, 40, 80)],
    "umap": [{"n_neighbors": k} for k in (15, 30, 50, 100, 200)],
    "ae": AE_DRAW,
}
# Values added in one direction when the selected candidate sits on the edge of a range
# (filled in by the notebook's edge step; the runner treats them like any other candidate).
EXTRA = json.loads((OUT / "extra_candidates.json").read_text()) if (OUT / "extra_candidates.json").exists() else {}


def tag(p):
    if not p: return "none"
    def v(x): return "-".join(map(str, x)) if isinstance(x, (list, tuple)) else f"{x:g}" if isinstance(x, float) else str(x)
    return "_".join(f"{k}{v(p[k])}" for k in sorted(p))


def candidates(method):
    """(configuration, list of q it serves, q to fit at) for every fit of METHOD, extras included."""
    cfgs = CONFIGS[method] + [c for c in EXTRA.get(method, {}).get("configs", [])]
    qs = sorted(set(QGRID[method]) | set(EXTRA.get(method, {}).get("q", [])))
    if method == "ae":
        return [(c, [c["q"]], c["q"]) for c in cfgs]
    if method in NESTED:
        return [(c, qs, max(qs)) for c in cfgs]
    return [(c, [q], q) for c in cfgs for q in qs]


# ---------------------------------------------------------------------------- fitting
_src = inspect.getsource(rm)
_patched = (_src.replace("subset_by_index=(n-2, n-1)", "subset_by_index=(n-QDIM, n-1)")
                .replace("eigsh(op, k=2,", "eigsh(op, k=QDIM,")
                .replace("n_components=2, metric", "n_components=QDIM, metric")
                .replace("if model.Y.shape != (len(X), 2)", "if model.Y.shape != (len(X), QDIM)"))
assert _patched.count("QDIM") == 4, "rotation_models changed; update the patch"
rmq = types.ModuleType("rotation_models_q"); rmq.__dict__["QDIM"] = 2
sys.modules["rotation_models_q"] = rmq
exec(compile(_patched, "rotation_models_q", "exec"), rmq.__dict__)


def _fit_ae(Xtr, Xva, c, seed=0, steps=6000, batch=128, lr=1e-3, eval_every=100):
    """Our autoencoder (rq4_noise_ae_tuning.ipynb): mirrored MLP, Adam, best clean-val checkpoint."""
    import torch, torch.nn as nn
    torch.set_num_threads(1)
    A = {"relu": nn.ReLU, "tanh": nn.Tanh}[c["act"]]

    class AE(nn.Module):
        def __init__(self, d, hidden, n_in=784):
            super().__init__()
            enc, dims = [], (n_in,) + tuple(hidden)
            for a, b in zip(dims[:-1], dims[1:]): enc += [nn.Linear(a, b), A()]
            self.encoder = nn.Sequential(*enc, nn.Linear(dims[-1], d))
            dec, rd = [], (d,) + tuple(hidden)[::-1]
            for a, b in zip(rd[:-1], rd[1:]): dec += [nn.Linear(a, b), A()]
            self.decoder = nn.Sequential(*dec, nn.Linear(rd[-1], n_in), nn.Sigmoid())
        def forward(self, x): return self.decoder(self.encoder(x))

    torch.manual_seed(seed); m = AE(c["q"], c["hidden"])
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=c["wd"])
    Xt, Xv = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(Xva, dtype=torch.float32)
    gen = torch.Generator().manual_seed(seed); best, st = np.inf, None
    for step in range(1, steps + 1):
        b = Xt[torch.randint(len(Xt), (batch,), generator=gen)]
        loss = ((m(b) - b) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
        if step % eval_every == 0:
            with torch.no_grad(): va = ((m(Xv) - Xv) ** 2).mean().item()
            if va < best: best, st = va, {k: v.clone() for k, v in m.state_dict().items()}
    m.load_state_dict(st); m.eval()
    def enc(Q):
        with torch.no_grad(): return m.encoder(torch.tensor(np.asarray(Q), dtype=torch.float32)).numpy()
    return types.SimpleNamespace(Y=enc(Xtr), transform=enc)


def fit(method, c, q, Xtr, Xva):
    """Map fitted on the clean training images: .Y (training embedding) and .transform(new images)."""
    if method == "pca":
        from sklearn.decomposition import PCA
        p = PCA(q, svd_solver="full").fit(Xtr)
        return types.SimpleNamespace(Y=p.transform(Xtr), transform=p.transform)
    if method == "ae":
        return _fit_ae(Xtr, Xva, c)
    rmq.QDIM = q
    if method == "umap":       # UMAP needs n_neighbors < n and at least q + 1 for its spectral start
        assert c["n_neighbors"] < len(Xtr)
    return rmq.fit(method, Xtr, c)


# ---------------------------------------------------------------------------- detector
def neg_log_rk(Q, R, k=K):
    d = euclidean_distances(Q, R)
    return -np.log(np.partition(d, k - 1, axis=1)[:, k - 1])


def form_scores(score):
    """(41 angles, n images) -> (41, n_forms): S_b(psi) for forms of FORM consecutive images."""
    return score.reshape(len(GRID), -1, FORM).sum(axis=2)


def estimate(S):
    """argmax over psi of S_b(psi), ties toward the smallest |psi| (index into GRID)."""
    return np.argmax(S - 1e-9 * np.abs(GRID)[:, None], axis=0)


def median_error(S, phi_form):
    return float(np.median(np.abs(GRID[estimate(S)] - phi_form)))


_DATA = {}
def data():
    if not _DATA:
        X, y = load_mnist(); _DATA.update(X=X, y=y, splits=make_splits())
    return _DATA


def val_forms(s):
    """The validation forms of rq4_noise_q_validation / rq4_noise_hparam_tuning."""
    D = data(); Xs = D["X"][D["splits"][s].val]; n = len(Xs)
    phi_form = np.random.default_rng(3000 + s).uniform(-W, W, n // FORM)
    scan = np.empty((n, 784), dtype=np.float32)
    for b, a in enumerate(phi_form):
        scan[b * FORM:(b + 1) * FORM] = render(Xs[b * FORM:(b + 1) * FORM], a)[0]
    Z = np.random.default_rng(4000 + s).normal(size=scan.shape).astype(np.float32)
    return phi_form, scan, Z


def cache_file(s, method, c, qfit, sd):
    return CACHE / method / f"split{s}_{tag(c)}_qfit{qfit}_sigma{sd}.npz"


def jobs(methods=("pca", "kpca", "le", "ae", "umap"), splits=SPLITS):
    """Every (method, split, configuration, fit dimension) whose scores are not cached yet."""
    return [(m, s, c, qf) for m in methods for s in splits for c, _, qf in candidates(m)
            if not all(cache_file(s, m, c, qf, sd).exists() for sd in SIGMAS)]


def run_job(method, s, c, qf, log=print):
    """Fit one candidate on split s and cache its form scores for every q it serves and every sigma."""
    served = next(sv for cc, sv, q in candidates(method) if cc == c and q == qf)
    (CACHE / method).mkdir(parents=True, exist_ok=True)
    t0 = time.time(); D = data(); sp = D["splits"][s]
    Xtr, _ = render(D["X"][sp.tr], 0.); Xva, _ = render(D["X"][sp.val], 0.)
    phi_form, scan, Z = val_forms(s)
    try:
        mdl = fit(method, c, qf, Xtr, Xva)
    except Exception as err:       # a configuration that cannot be fitted is recorded, not fatal
        log(f"split {s} {method} {tag(c)} q={qf}: FIT FAILED {type(err).__name__}: {err}")
        for sd in SIGMAS:
            np.savez_compressed(cache_file(s, method, c, qf, sd), failed=str(err), phi=phi_form)
        return
    for sd in SIGMAS:
        f = cache_file(s, method, c, qf, sd)
        if f.exists(): continue
        noisy = np.clip(scan + sd * Z, 0, 1).astype(np.float32)
        cand = np.concatenate([render(noisy, -float(a))[0] for a in GRID])       # (41 * 2000, 784)
        E = np.asarray(mdl.transform(cand)); R = np.asarray(mdl.Y)
        out = dict(phi=phi_form)
        for q in served:
            sc = np.concatenate([neg_log_rk(E[i:i + 8000, :q], R[:, :q]) for i in range(0, len(E), 8000)])
            out[f"q{q}"] = form_scores(sc.reshape(len(GRID), -1)).astype(np.float32)
        tmp = f.with_suffix(".tmp.npz"); np.savez_compressed(tmp, **out); tmp.rename(f)   # atomic
    log(f"split {s} {method} {tag(c)} q={qf}: {time.time() - t0:.0f}s")


def _worker(job):
    import os
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    run_job(*job, log=lambda m: print(m, flush=True))


def run_all(methods=("pca", "kpca", "le", "ae", "umap"), n_workers=None):
    """Run every missing job in parallel (one process per job, cheap methods first). Resumable."""
    import os, multiprocessing as mp
    todo = jobs(methods)
    n_workers = n_workers or max(1, (os.cpu_count() or 2) - 1)
    print(f"{len(todo)} fits to run on {n_workers} workers", flush=True)
    if not todo: return
    with mp.get_context("spawn").Pool(n_workers, maxtasksperchild=1) as pool:
        for _ in pool.imap_unordered(_worker, todo): pass


# ---------------------------------------------------------------------------- one-time test
TEST_CACHE = OUT / "cache_test"
AE_TEST_SEEDS = [0, 1, 2]          # as in rq4_noise_ae_tuning: test averaged over three trainings


def test_forms(s):
    """The test forms of rq4_noise_pca / rq4_noise_methods (angles 1000+s, noise 2000+s)."""
    D = data(); Xs = D["X"][D["splits"][s].te]; n = len(Xs)
    phi_form = np.random.default_rng(1000 + s).uniform(-W, W, n // FORM)
    scan = np.empty((n, 784), dtype=np.float32)
    for b, a in enumerate(phi_form):
        scan[b * FORM:(b + 1) * FORM] = render(Xs[b * FORM:(b + 1) * FORM], a)[0]
    Z = np.random.default_rng(2000 + s).normal(size=scan.shape).astype(np.float32)
    return phi_form, scan, Z


def vote5(Q, R, labels, k=K):
    """Uniform 5-NN vote in pixel space (ties -> smaller digit; distance ties -> training-row order)."""
    d = euclidean_distances(Q, R)
    idx = np.argsort(d, axis=1, kind="stable")[:, :k]
    return np.stack([(labels[idx] == c).sum(1) for c in range(10)], 1).argmax(1)


def selected():
    import pandas as pd
    sel = pd.read_csv(OUT / "selected.csv").set_index("method")
    out = {}
    for m, r in sel.iterrows():
        c = next(c for c, sv, qf in candidates(m) if tag(c) == r.selected_config and int(r.selected_q) in sv)
        out[m] = (c, int(r.selected_q))
    return out


def test_file(s, method, seed=0):
    return TEST_CACHE / f"split{s}_{method}_seed{seed}.npz"


def test_jobs(methods=("pca", "kpca", "le", "ae", "umap")):
    sel = selected()
    return [(m, s, seed) for m in methods if m in sel for s in SPLITS
            for seed in (AE_TEST_SEEDS if m == "ae" else [0]) if not test_file(s, m, seed).exists()]


def run_test_job(method, s, seed=0, log=print):
    """Fit the selected candidate on split s, run the detector on the TEST forms, correct each form with
    its estimate, and record the angle estimates and pixel 5-NN votes (uncorrected, corrected, true angle)."""
    c, q = selected()[method]
    TEST_CACHE.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); D = data(); sp = D["splits"][s]
    Xtr, _ = render(D["X"][sp.tr], 0.); Xva, _ = render(D["X"][sp.val], 0.); ytr = D["y"][sp.tr]
    phi_form, scan, Z = test_forms(s)
    if method == "ae":
        mdl = _fit_ae(Xtr, Xva, c, seed=seed)
    else:
        mdl = fit(method, c, q if method != "ae" else c["q"], Xtr, Xva)
    R = np.asarray(mdl.Y)[:, :q]
    out = dict(phi=phi_form, y=D["y"][sp.te], params=json.dumps(c), q=q)
    for sd in SIGMAS:
        noisy = np.clip(scan + sd * Z, 0, 1).astype(np.float32)
        cand = np.concatenate([render(noisy, -float(a))[0] for a in GRID])
        E = np.asarray(mdl.transform(cand))[:, :q]
        sc = np.concatenate([neg_log_rk(E[i:i + 8000], R) for i in range(0, len(E), 8000)])
        S = form_scores(sc.reshape(len(GRID), -1)); est = GRID[estimate(S)]
        corrected = np.concatenate([render(noisy[b * FORM:(b + 1) * FORM], -float(a))[0] for b, a in enumerate(est)])
        oracle = np.concatenate([render(noisy[b * FORM:(b + 1) * FORM], -float(a))[0] for b, a in enumerate(phi_form)])
        out[f"S|{sd}"] = S.astype(np.float32); out[f"est|{sd}"] = est
        out[f"pred_corrected|{sd}"] = vote5(corrected, Xtr, ytr).astype(np.int8)
        out[f"pred_uncorrected|{sd}"] = vote5(noisy, Xtr, ytr).astype(np.int8)
        out[f"pred_oracle|{sd}"] = vote5(oracle, Xtr, ytr).astype(np.int8)
    f = test_file(s, method, seed); tmp = f.with_suffix(".tmp.npz"); np.savez_compressed(tmp, **out); tmp.rename(f)
    log(f"TEST split {s} {method} {tag(c)} q={q} seed={seed}: {time.time() - t0:.0f}s")


def _test_worker(job):
    import os
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    run_test_job(*job, log=lambda m: print(m, flush=True))


def run_test(methods=("pca", "kpca", "le", "ae", "umap"), n_workers=None):
    import os, multiprocessing as mp
    todo = test_jobs(methods)
    n_workers = n_workers or max(1, (os.cpu_count() or 2) - 1)
    print(f"{len(todo)} test fits to run on {n_workers} workers", flush=True)
    if not todo: return
    with mp.get_context("spawn").Pool(n_workers, maxtasksperchild=1) as pool:
        for _ in pool.imap_unordered(_test_worker, todo): pass


def load_test():
    """Per split, method, seed and sigma: median angle error and pixel 5-NN accuracies."""
    import pandas as pd
    rows = []
    for f in sorted(TEST_CACHE.glob("split*_seed*.npz")):
        z = np.load(f); s, m, seed = f.stem.split("_"); y = z["y"]
        for sd in SIGMAS:
            rows.append(dict(split=int(s[5:]), method=m, seed=int(seed[4:]), sigma=sd, q=int(z["q"]), params=str(z["params"]),
                             angle_error=float(np.median(np.abs(z[f"est|{sd}"] - z["phi"]))),
                             acc_uncorrected=float((z[f"pred_uncorrected|{sd}"] == y).mean()),
                             acc_corrected=float((z[f"pred_corrected|{sd}"] == y).mean()),
                             acc_true_angle=float((z[f"pred_oracle|{sd}"] == y).mean()),
                             on_edge=float(np.mean(np.abs(z[f"est|{sd}"]) == GRID.max()))))
    return pd.DataFrame(rows)


def load(method):
    """Long table: split, method, config tag, q, sigma, median angle error of the 100 forms."""
    import pandas as pd
    rows = []
    for c, served, qf in candidates(method):
        for s in SPLITS:
            for sd in SIGMAS:
                f = cache_file(s, method, c, qf, sd)
                if not f.exists(): continue
                z = np.load(f)
                for q in served:
                    med = np.nan if "failed" in z.files else median_error(z[f"q{q}"], z["phi"])
                    rows.append(dict(method=method, config=tag(c), params=json.dumps(c), q=q,
                                     split=s, sigma=sd, median=med))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    # python notebooks/rq4_joint_tuning.py [METHOD ...] [--workers N]          validation fits (tuning)
    # python notebooks/rq4_joint_tuning.py --test [METHOD ...] [--workers N]   one-time test of selected.csv
    args = sys.argv[1:]; nw = None
    if "--workers" in args:
        i = args.index("--workers"); nw = int(args[i + 1]); del args[i:i + 2]
    if "--test" in args:
        args.remove("--test"); run_test(tuple(args) or ("pca", "kpca", "le", "ae", "umap"), nw)
    else:
        run_all(tuple(args) or ("pca", "kpca", "le", "ae", "umap"), nw)
