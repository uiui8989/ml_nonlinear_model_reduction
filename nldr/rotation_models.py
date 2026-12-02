"""Image rendering and frozen 2D maps shared by the two rotation notebooks."""
from dataclasses import dataclass
from inspect import signature

import numpy as np
from scipy import ndimage
from scipy.linalg import eigh
from scipy.sparse import csr_matrix, diags
from scipy.sparse.csgraph import connected_components, shortest_path
from scipy.sparse.linalg import LinearOperator, eigsh
from sklearn.metrics.pairwise import euclidean_distances

PREPROCESS_SPEC = ("gray01;pad=8;target_rc=(21.5,21.5);about=intensity_com;"
                   "interpolation=bilinear;inverse_rectified_ccw;zero_background;"
                   "residual_shift_if_gt=1e-4px;central_crop=28;blur_sigma=0")
GRIDS = {
    "kpca": ([{"kernel": "poly", "degree": p} for p in (2, 3, 5)]
             + [{"kernel": "rbf", "sigma_factor": c} for c in (.1, .3, 1., 3., 10.)]),
    "le": [{"n_neighbors": k, "weighting": w} for k in (12, 20, 40, 80)
           for w in ("binary", "gaussian")],
    "isomap": [{"n_neighbors": k} for k in (5, 10, 20, 50, 100)],
    "umap": [{"n_neighbors": k} for k in (5, 10, 15, 30, 50)]
}


def _centroid(im):
    rows, cols = im.sum(axis=1), im.sum(axis=0)
    return np.array([np.arange(len(rows)) @ rows, np.arange(len(cols)) @ cols]) / rows.sum()


def render(X, angle=0., blur=0.):
    """Direct inverse map of each source, preserving order. Blank COM and loss are NaN."""
    images = np.asarray(X).reshape(-1, 28, 28)
    if not np.isfinite(images).all() or images.min() < 0 or images.max() > 1:
        raise ValueError("Expected original finite grayscale intensities in [0,1]")
    if blur not in (0., .5):
        raise ValueError("Supported blur sigmas are 0 and 0.5 pixel")
    output = np.zeros_like(images, dtype=np.float32)
    info = {key: np.full(len(images), np.nan) for key in
            ("center_error", "crop_loss", "padded_error")}
    goal = np.array([21.5, 21.5])
    theta = np.deg2rad(angle)
    # Output row, column -> input row, column. A pixel to the right rotates upward.
    inv = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
    for i, src in enumerate(images):
        if not src.any():
            continue
        padded = np.pad(src.astype(float), 8)
        if blur:
            padded = ndimage.gaussian_filter(padded, blur, mode="constant", cval=0)
        offset = _centroid(padded) - inv @ goal
        warped = ndimage.affine_transform(padded, inv, offset=offset,
                                          order=1, mode="constant", prefilter=False)
        residual = goal - _centroid(warped)
        if np.linalg.norm(residual) > 1e-4:
            warped = ndimage.shift(warped, residual, order=1, mode="constant", prefilter=False)
        crop = warped[8:36, 8:36]
        output[i] = crop
        info["padded_error"][i] = np.linalg.norm(_centroid(warped) - goal)
        info["crop_loss"][i] = max(0., 1. - crop.sum() / warped.sum())
        if crop.any():
            info["center_error"][i] = np.linalg.norm(_centroid(crop) - 13.5)
    return output.reshape(-1, 784), info


class Geometry:
    """Reusable clean training distances and neighbor order within one split."""
    def __init__(self, X):
        self.X = np.asarray(X, dtype=float)
        self.dist = euclidean_distances(self.X)
        np.fill_diagonal(self.dist, np.inf)
        self.order = np.argsort(self.dist, axis=1, kind="stable")
        self.median_distance = float(np.median(self.dist[np.triu_indices(len(X), k=1)]))
        np.fill_diagonal(self.dist, 0.)

    def edges(self, k):
        n = len(self.X)
        src = np.repeat(np.arange(n), k)
        tgt = self.order[:, :k].ravel()
        codes = np.unique(np.minimum(src, tgt) * n + np.maximum(src, tgt))
        lo, hi = np.divmod(codes, n)
        assert np.all(lo < hi)
        return lo, hi, self.dist[lo, hi]


def _graph(n, lo, hi, val):
    return csr_matrix((np.tile(val, 2), (np.r_[lo, hi], np.r_[hi, lo])), shape=(n,n))


def _neighbors(Q, X, k):
    dist = euclidean_distances(np.atleast_2d(Q).astype(float), X)
    idx = np.argsort(dist, axis=1, kind="stable")[:, :k]
    return idx, np.take_along_axis(dist, idx, axis=1)


@dataclass
class Embedding:
    Y: np.ndarray
    transform: object
    info: dict
    diagnostic: object


class DisconnectedGraph(ValueError):
    def __init__(self, components):
        self.components = int(components)
        super().__init__(f"Training graph has {self.components} components (no repair)")


def _spectral(K):
    mean = K.mean(axis=0)
    centered = K - mean[:, None] - mean[None, :] + mean.mean()
    n = len(mean)
    lam, U = eigh(centered, subset_by_index=(n-2, n-1), check_finite=False)
    lam, U = lam[::-1], U[:, ::-1]
    if lam.min() <= 0:
        raise ValueError("Two positive eigenvalues required")
    return U * np.sqrt(lam), U / np.sqrt(lam), mean


def _center_rows(rows, mean):
    return rows - rows.mean(axis=1, keepdims=True) - mean + mean.mean()


def _kpca(g, p):
    sigma = np.nan
    if p["kernel"] == "poly":
        def kernel(Q):
            return (1 + (np.atleast_2d(Q) @ g.X.T) / 784.) ** p["degree"]
        K = kernel(g.X)
    else:
        sigma = p["sigma_factor"] * g.median_distance
        if sigma <= 0:
            raise ValueError("Nonpositive RBF bandwidth")
        def kernel(Q):
            sq = euclidean_distances(np.atleast_2d(Q).astype(float), g.X, squared=True)
            return np.exp(-.5 * sq / sigma**2)
        K = np.exp(-.5 * (g.dist / sigma)**2)
    Y, basis, mean = _spectral(K)

    def transform(Q):
        return _center_rows(kernel(Q), mean) @ basis

    def diagnostic(x0, x1):
        pair = np.vstack([x0, x1])
        diff = np.diff(_center_rows(kernel(pair), mean), axis=0)[0]
        step = diff @ basis
        return dict(kernel=p["kernel"], centered_kernel_change_l2=np.linalg.norm(diff),
                    reconstructed_move_l2=np.linalg.norm(step),
                    projection_residual=np.linalg.norm(step - np.diff(transform(pair),axis=0)[0]))
    return Embedding(Y, transform, {"sigma": sigma}, diagnostic)


def _le(g, p):
    k, weighting = p["n_neighbors"], p["weighting"]
    lo, hi, lengths = g.edges(k)
    tau = float(np.median(lengths)) if weighting == "gaussian" else np.nan
    if weighting == "gaussian" and tau <= 0:
        raise ValueError("Nonpositive Gaussian graph bandwidth")
    weights = np.ones_like(lengths) if weighting == "binary" else np.exp(-.5*(lengths/tau)**2)
    W = _graph(len(g.X), lo, hi, weights)
    degree = W.sum(axis=1).A1
    components, labels = connected_components(W, directed=False)
    mass = np.bincount(labels, weights=degree)
    constants = csr_matrix((np.sqrt(degree / mass[labels]), (np.arange(len(labels)), labels)))
    inv_root = diags(1 / np.sqrt(degree))
    normalized = inv_root @ W @ inv_root
    def deflate(v):
        return normalized @ v - 3 * (constants @ (constants.T @ v))
    op = LinearOperator(W.shape, matvec=deflate, dtype=float)
    mu, U = eigsh(op, k=2, which="LA", tol=1e-10,
                  v0=np.random.default_rng(0).normal(size=len(labels)))
    mu, Y = mu[::-1], inv_root @ U[:, ::-1]
    assert np.min(np.abs(mu)) > 1e-8
    DF = degree[:, None] * Y
    assert np.allclose(constants.T @ U, 0, atol=1e-7)
    assert np.max(np.linalg.norm(W @ Y - DF * mu, axis=0) / np.linalg.norm(DF, axis=0)) < 1e-7

    def neighbors(Q):
        ids, ds = _neighbors(Q, g.X, k)
        lw = np.zeros_like(ds) if weighting == "binary" else -.5*(ds/tau)**2
        weights = np.exp(lw - lw.max(axis=1, keepdims=True))
        return ids, weights / weights.sum(axis=1, keepdims=True)

    def transform(Q):
        ids, ww = neighbors(Q)
        return np.einsum("nk,nkq->nq", ww, Y[ids]) / mu

    def diagnostic(x0,x1):
        pair = np.vstack([x0, x1])
        ids, ww = neighbors(pair)
        coeff = np.zeros((2, len(Y)))
        coeff[np.arange(2)[:, None], ids] = ww
        delta = coeff[1] - coeff[0]
        retained = np.intersect1d(*ids)
        step = delta @ Y / mu
        return dict(weighting=weighting, n_input_neighbors_replaced=k-len(retained),
                    retained_weight_change_l1=np.abs(delta[retained]).sum(),
                    reconstructed_move_l2=np.linalg.norm(step),
                    projection_residual=np.linalg.norm(step-np.diff(transform(pair),axis=0)[0]))
    return Embedding(Y, transform, {"graph_components": components, "graph_repaired": False,
                                    "tau": tau}, diagnostic)


def _isomap(g, p):
    k = p["n_neighbors"]
    lo,hi,length = g.edges(k)
    graph = _graph(len(g.X), lo, hi, length)
    components = connected_components(graph, directed=False, return_labels=False)
    if components != 1:
        raise DisconnectedGraph(components)
    geo = shortest_path(graph, directed=False, method="D")
    Y, basis, mean = _spectral(-.5*geo**2)

    def profiles(Q):
        inds, distances = _neighbors(Q, g.X, k)
        out = np.empty((len(inds), len(g.X)))
        for j, (ii, dd) in enumerate(zip(inds, distances)):
            out[j] = np.min(geo[ii] + dd[:, None], axis=0)
        return inds, out

    def transform(Q):
        _, lengths = profiles(Q)
        return _center_rows(-.5*lengths**2, mean) @ basis

    def diagnostic(x0,x1):
        pair = np.vstack([x0,x1])
        ii, paths = profiles(pair)
        delta = -.5*(paths[1]**2 - paths[0]**2)
        step = (delta - delta.mean()) @ basis
        return dict(n_input_neighbors_replaced=k-len(np.intersect1d(*ii)),
                    geodesic_profile_change_rms=np.sqrt(np.mean(np.diff(paths,axis=0)**2)),
                    reconstructed_move_l2=np.linalg.norm(step),
                    projection_residual=np.linalg.norm(step-np.diff(transform(pair),axis=0)[0]))
    return Embedding(Y, transform, {"graph_components": 1, "graph_repaired": False}, diagnostic)


def _umap(X,p):
    from umap import UMAP
    k = p["n_neighbors"]
    opts = dict(n_neighbors=k, n_components=2, metric="euclidean", min_dist=.1,
                random_state=0, transform_seed=42, n_jobs=1, init="spectral",
                n_epochs=None, spread=1., negative_sample_rate=5, learning_rate=1.)
    # New versions expose the legacy SGD layout explicitly. On older versions it is the default.
    if "compatibility_layout" in signature(UMAP).parameters:
        opts["compatibility_layout"] = True
    model = UMAP(**opts).fit(np.asarray(X, dtype=np.float32))

    def diagnostic(x0,x1):
        # Ask the fitted UMAP itself for its bipartite fuzzy query-to-training weights.
        # A shallow copy only changes its requested OUTPUT, and leaves the experiment fixed.
        from copy import copy
        view = copy(model)
        view.transform_mode = "graph"
        w = view.transform(np.vstack([x0,x1]).astype(np.float32)).toarray()
        ii = [np.flatnonzero(row) for row in w]
        return dict(n_input_neighbors_replaced=len(np.setdiff1d(ii[1],ii[0])),
                    edge_weight_change_l1=np.abs(w[1]-w[0]).sum(),
                    strongest_destination_training_index=int(w[1].argmax()),
                    fit_seed=0, transform_seed=42)
    return Embedding(model.embedding_, model.transform, opts, diagnostic)


def fit(method, X, params, geometry=None):
    """Fit one frozen map. Optional Geometry must be for these exact training rows."""
    if method == "umap":
        model = _umap(X, params)
    else:
        g = Geometry(X) if geometry is None else geometry
        if geometry is not None and not np.array_equal(g.X, X):
            raise ValueError("Geometry belongs to different training inputs")
        model = {"kpca": _kpca, "le": _le, "isomap": _isomap}[method](g, params)
    if model.Y.shape != (len(X), 2) or not np.isfinite(model.Y).all():
        raise ValueError("Invalid training map")
    return model
