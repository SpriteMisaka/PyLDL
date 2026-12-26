import sys
from typing import Optional
from itertools import chain

import numpy as np
from scipy import stats

from pyldl.algorithms.utils import _clip, _reduction, _1d, kl_divergence, DEFAULT_METRICS, DEFAULT_METRICS_GLD
from sklearn.metrics import accuracy_score, precision_score, recall_score, precision_recall_fscore_support, roc_auc_score


sys.modules['pyldl.metrics.DEFAULT_METRICS'] = DEFAULT_METRICS

sys.modules['pyldl.metrics.DEFAULT_METRICS_GLD'] = DEFAULT_METRICS_GLD

_METRIC_REGISTRY = {}

def _register(prefix, larger=False, name=None):
    def decorator(func):
        _METRIC_REGISTRY[name or func.__name__] = (prefix, larger)
        return func
    return decorator

EPS = np.finfo(float).eps

LOG2 = np.log(2)


@_register("D")
@_reduction
@_1d
def chebyshev(D, D_pred):
    r"""Chebyshev distance. It is defined as:

    .. math::

        \text{Cheby.}(\boldsymbol{u}, \boldsymbol{v}) = \max_j \left\vert u_j - v_j \right\vert\text{.}
    """
    return np.max(np.abs(D - D_pred), 1)


@_register("D")
@_reduction
@_clip
@_1d
def clark(D, D_pred):
    r"""Clark distance. It is defined as:

    .. math::

        \text{Clark}(\boldsymbol{u}, \boldsymbol{v}) = \sqrt{\sum^c_{j=1}\frac{\left( u_j - v_j \right)^2}{\left( u_j + v_j \right)^2}}\text{.}
    """
    return np.sqrt(np.sum(np.power(D - D_pred, 2) / np.power(D + D_pred, 2), 1))


@_register("D")
@_reduction
@_clip
@_1d
def canberra(D, D_pred):
    r"""Canberra distance. It is defined as:

    .. math::

        \text{Can.}(\boldsymbol{u}, \boldsymbol{v}) = \sum^c_{j=1}\frac{\left\vert u_j - v_j \right\vert}{u_j + v_j}\text{.}
    """
    return np.sum(np.abs(D - D_pred) / (D + D_pred), 1)


sys.modules['pyldl.metrics.kl_divergence'] = kl_divergence
_register("D")(kl_divergence)


@_register("D")
@_reduction
@_clip
@_1d
def js_divergence(D, D_pred):
    r"""Jensen-Shannon divergence. It is defined as:

    .. math::

        \text{JSD}(\boldsymbol{u}, \boldsymbol{v}) = \frac{1}{2}\text{KLD}\left(\boldsymbol{u} \bigg\Vert \frac{1}{2}(\boldsymbol{u} + \boldsymbol{v}) \right) + \frac{1}{2}\text{KLD}\left(\boldsymbol{v} \bigg\Vert \frac{1}{2}(\boldsymbol{u} + \boldsymbol{v}) \right)\text{.}

    """
    M = .5 * (D + D_pred)
    return .5 * kl_divergence(D, M, reduction=None) + .5 * kl_divergence(D_pred, M, reduction=None)


@_register("D", larger=True)
@_reduction
@_1d
def cosine(D, D_pred):
    r"""Cosine similarity. It is defined as:

    .. math::

        \text{Cosine}(\boldsymbol{u}, \boldsymbol{v}) = \frac{\sum^c_{j=1}u_j v_j}{\sqrt{\sum^c_{j=1}u_j^2}\sqrt{\sum^c_{j=1}v_j^2}}\text{.}
    """
    from sklearn.metrics.pairwise import paired_cosine_distances
    return 1 - paired_cosine_distances(D, D_pred)


@_register("D", larger=True)
@_reduction
@_1d
def intersection(D, D_pred):
    r"""Intersection similarity. It is defined as:

    .. math::

        \text{Int.}(\boldsymbol{u}, \boldsymbol{v}) = \sum^c_{j=1} \min\left(u_j, v_j\right)\text{.}
    """
    return 1 - 0.5 * np.sum(np.abs(D - D_pred), 1)


@_register("D")
@_reduction
@_1d
def euclidean(D, D_pred):
    r"""Euclidean distance. It is defined as:

    .. math::

        \text{Eucl.}(\boldsymbol{u}, \boldsymbol{v}) = \sqrt{\sum^c_{j=1}\left( u_j - v_j \right)^2}\text{.}
    """
    return np.sqrt(np.sum((D - D_pred) ** 2, 1))


@_register("D")
@_reduction
@_clip
@_1d
def sorensen(D, D_pred):
    r"""
    .. raw:: html

        S&oslash;rensen's distance. It is defined as:

    .. math::

        \text{S}\phi\text{ren.}(\boldsymbol{u}, \boldsymbol{v}) = \frac{\sum^c_{j=1}\left\vert u_j - v_j \right\vert}{\sum^c_{j=1}\left( u_j + v_j \right)}\text{.}
    """
    return (np.sum(np.abs(D - D_pred), 1) / np.sum(D + D_pred, 1))


@_register("D")
@_reduction
@_clip
@_1d
def chi2(D, D_pred):
    r"""Chi-squared distance. It is defined as:

    .. math::

        \chi^2(\boldsymbol{u}, \boldsymbol{v}) = \sum^c_{j=1}\frac{\left( u_j - v_j \right)^2}{u_j + v_j}\text{.}
    """
    return np.sum((D - D_pred) ** 2 / (D + D_pred), 1)


@_register("D")
@_reduction
@_clip
@_1d
def wave_hedges(D, D_pred):
    r"""Wave-Hedges distance. It is defined as:

    .. math::

        \text{WHD}(\boldsymbol{u}, \boldsymbol{v}) = \sum^c_{j=1}\frac{\left| u_j - v_j \right|}{\max (u_j, v_j)}\text{.}
    """
    return np.sum(np.abs(D - D_pred) / np.maximum(D, D_pred), 1)


@_register("D", larger=True)
@_reduction
@_1d
def fidelity(D, D_pred):
    r"""Fidelity similarity. It is defined as:

    .. math::

        \text{Fid.}(\boldsymbol{u}, \boldsymbol{v}) = \sum^c_{j=1} \sqrt{u_j v_j}\text{.}
    """
    return np.sum(np.sqrt(D * D_pred), 1)


@_register("D", larger=True)
@_reduction
@_1d
def spearman(D, D_pred, transpose=False):
    r"""Spearman's rank correlation coefficient. It is defined as:

    .. math::

        \text{Spear.}(\boldsymbol{u}, \boldsymbol{v}) = 1 - \frac{6 \sum_{j=1}^{c} (\rho(u_j) - \rho(v_j))^2 }{c(c^2 - 1)}\text{,}

    where :math:`\rho(\cdot)` is the rank of the element in the vector.
    """
    D, D_pred = map(lambda X: np.transpose(X) if transpose else X, [D, D_pred])
    return np.array([stats.spearmanr(D[i], D_pred[i])[0] for i in range(D.shape[0])])


spearmanT = lambda G, G_pred: spearman(G, G_pred, transpose=True)
_register("G", larger=True, name="spearmanT")(spearmanT)


@_register("D", larger=True)
@_reduction
@_1d
def kendall(D, D_pred, transpose=False):
    r"""Kendall's rank correlation coefficient. It is defined as:

    .. math::

        \text{Ken.}(\boldsymbol{u}, \boldsymbol{v}) = \frac{2 \sum_{j < k} \text{sgn}(u_j - u_k) \text{sgn}(v_j - v_k) }{c (c-1)}\text{.}
    """
    D, D_pred = map(lambda X: np.transpose(X) if transpose else X, [D, D_pred])
    return np.array([stats.kendalltau(D[i], D_pred[i], variant='b')[0] for i in range(D.shape[0])])


kendallT = lambda G, G_pred: kendall(G, G_pred, transpose=True)
_register("G", larger=True, name="kendallT")(kendallT)


@_register("D", larger=True)
@_reduction
@_1d
def dpa(D, D_pred):
    r"""Degree percentile average (DPA) is proposed in paper :cite:`2024:jia`. It is defined as:

    .. math::

        \text{DPA}(\boldsymbol{u}, \boldsymbol{v}) = \frac{1}{c} \sum_{j=1}^{c} u_j \rho(v_j)\text{,}

    where :math:`\rho(\cdot)` is the rank of the element in the vector.
    """
    return np.mean(stats.rankdata(D_pred, axis=1) * D, axis=1)


def _uniform_vector(shape, scale=0.):
    u = 1 / shape[1] * np.ones(shape)
    if scale > 0:
        u += np.random.normal(0, scale, size=shape)
        u /= np.sum(u, axis=1, keepdims=True)
    return u


@_register("D", larger=True)
@_1d
def mu(D, D_pred):
    r"""The :math:`\mu` metric is proposed in paper :cite:`2025:li`. Its KL-divergence-based form is defined as:

    .. math::

        \mu(\boldsymbol{U}, \boldsymbol{V}) = \frac{1}{\delta_0} \int_0^{\delta_0} \frac{1}{n} \sum_{i=1}^{n} \mathbb{I} (\text{KLD}(\boldsymbol{u}_i, \boldsymbol{v}_i) \le \delta) \mathrm{d}\delta\text{,}

    where :math:`\delta_0 = \mathbb{E}_n[\text{KLD}(\boldsymbol{u}_i, \boldsymbol{c})]` and :math:`\boldsymbol{c}` is a uniform vector.
    """
    x0 = kl_divergence(D, _uniform_vector(D.shape))
    kld = kl_divergence(D, D_pred, reduction=None)
    return 1. - np.mean(np.minimum(kld, x0)) / x0


def jsd_dirichlet_expectation(alpha, beta):
    r"""Estimate the Jensen-Shannon divergence expectation of two Dirichlet distributions.
    """
    from scipy.special import digamma
    from pyldl.algorithms.utils import shannon_entropy

    alpha0 = np.sum(alpha)
    beta0 = np.sum(beta)
    gamma = .5 * (alpha / alpha0 + beta / beta0)

    var_alpha = alpha * (alpha0 - alpha) / (alpha0**2 * (alpha0 + 1))
    var_beta  = beta  * (beta0 - beta)  / (beta0**2 * (beta0 + 1))

    term1 = shannon_entropy(gamma)
    term2 = -(1. / 8.) * np.sum((var_alpha + var_beta) / gamma)
    term3 = .5 * np.sum(alpha / alpha0 * (digamma(alpha + 1) - digamma(alpha0 + 1)))
    term4 = .5 * np.sum(beta / beta0 * (digamma(beta + 1) - digamma(beta0 + 1)))
    return term1 + term2 + term3 + term4


def jsd_dirichlet_variance(alpha, beta):
    r"""Estimate the Jensen-Shannon divergence variance of two Dirichlet distributions.
    """
    alpha0 = np.sum(alpha)
    beta0 = np.sum(beta)
    c = len(alpha)

    mu = alpha / alpha0
    nu = beta / beta0
    gamma = .5 * (mu + nu)

    g_alpha = .5 * np.log(mu / gamma)
    g_beta = .5 * np.log(nu / gamma)
    g = np.hstack([g_alpha, g_beta])

    a_diag = .5 / mu - .25 / gamma
    b_diag = -.25 / gamma
    c_diag = .5 / nu - .25 / gamma

    A = np.diag(a_diag)
    C = np.diag(c_diag)
    B = np.diag(b_diag)

    H = np.block([[A, B], [B, C]])

    denom_a = alpha0**2 * (alpha0 + 1)
    denom_b = beta0**2 * (beta0 + 1)

    Sigma_d = np.empty((c, c))
    Sigma_t = np.empty((c, c))

    for i in range(c):
        for j in range(c):
            if i == j:
                Sigma_d[i, j] = alpha[i] * (alpha0 - alpha[i]) / denom_a
                Sigma_t[i, j] = beta[i]  * (beta0 - beta[i])  / denom_b
            else:
                Sigma_d[i, j] = -alpha[i] * alpha[j] / denom_a
                Sigma_t[i, j] = -beta[i]  * beta[j]  / denom_b

    Sigma = np.block([[Sigma_d, np.zeros((c, c))], [np.zeros((c, c)), Sigma_t]])
    SH = Sigma @ H
    return g.T @ Sigma @ g + .5 * np.trace(SH @ SH)


@_1d
def _nu(D, D_pred, type=None, min_beta=3.):

    def _rapxcr12(D, D_pred, min_beta):
        from pyldl.algorithms.utils import estimate_alpha
        alpha = estimate_alpha(D)
        beta = estimate_alpha(D_pred) if type == 1 else alpha
        mean = jsd_dirichlet_expectation(alpha, beta) / LOG2
        var = jsd_dirichlet_variance(alpha, beta) / (LOG2 * LOG2)

        if min_beta is not None:
            var_max = mean * (1. - mean)**2 / (min_beta + 1. - mean)
            var = min(var, var_max)

        w = mean * (1. - mean) / var - 1.
        a, b = mean * w, (1. - mean) * w
        return (a + b) / a

    jsdlog2 = js_divergence(D, D_pred) / LOG2
    if type != 3:
        return 1. - _rapxcr12(D, D_pred, min_beta) * jsdlog2
    _rapxcr3 = js_divergence(D, _uniform_vector(D.shape))
    return 1. - (jsdlog2) / (_rapxcr3 / LOG2 + EPS)


@_register("D", larger=True)
def nu1(D, D_pred, *args, **kwargs):
    return _nu(D, D_pred, type=1, *args, **kwargs)


@_register("D", larger=True)
def nu2(D, D_pred, *args, **kwargs):
    return _nu(D, D_pred, type=2, *args, **kwargs)


@_register("D", larger=True)
def nu3(D, D_pred):
    return _nu(D, D_pred, type=3)


@_register("D")
@_reduction
@_1d
def divisiveness_error(D, D_pred, pos, neg):
    P, N = map(lambda x: np.reshape(x, (-1, 1)), [pos, neg])
    psi = lambda X: np.minimum(X @ P, X @ N)
    return np.abs(psi(D) - psi(D_pred))


@_register("D")
@_reduction
@_1d
def worst_divisiveness_error(D, D_pred, pos, neg):
    r"""Worst-case divisiveness error over all camp affiliations bounded by ``pos`` and ``neg``. It is defined as:

    .. math::

        \text{WDVSE}(\boldsymbol{u}, \boldsymbol{v}) = \max_{\boldsymbol{0} \le \boldsymbol{\rho} \le \bar{\boldsymbol{\rho}},\, \boldsymbol{0} \le \boldsymbol{\eta} \le \bar{\boldsymbol{\eta}}} \left\vert \psi_{\boldsymbol{\rho}, \boldsymbol{\eta}}(\boldsymbol{u}) - \psi_{\boldsymbol{\rho}, \boldsymbol{\eta}}(\boldsymbol{v}) \right\vert\text{,}

    where :math:`\psi_{\boldsymbol{\rho}, \boldsymbol{\eta}}(\boldsymbol{q}) = \min(\boldsymbol{\rho}^\top \boldsymbol{q}, \boldsymbol{\eta}^\top \boldsymbol{q})` is the divisiveness used by ``divisiveness_error``, and :math:`\bar{\boldsymbol{\rho}}` and :math:`\bar{\boldsymbol{\eta}}` are ``pos`` and ``neg``. The maximum is evaluated exactly in closed form, without sampling.
    """
    pos, neg = np.asarray(pos, dtype=float), np.asarray(neg, dtype=float)
    result = np.zeros(D.shape[0])
    for Q, R in ((D_pred, D), (D, D_pred)):
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = np.clip(np.where(Q > 0., R / Q, 1.), 0., 1.)
        lam = np.concatenate([np.zeros((Q.shape[0], 1)), np.ones((Q.shape[0], 1)), ratio], axis=1)
        excess = np.maximum(lam[..., None] * Q[:, None] - R[:, None], 0.)
        for S, T in ((pos, neg), (neg, pos)):
            value = (1. - lam) * (Q @ T)[:, None] + excess @ S
            result = np.maximum(result, np.min(value, axis=1))
    return result


def _mean(D, D_pred, op, mode='macro'):
    if mode == 'macro':
        if len(D.shape) == 2:
            D = np.sum(D * np.arange(1, D.shape[1] + 1), axis=1)
        if len(D_pred.shape) == 2:
            D_pred = np.sum(D_pred * np.arange(1, D_pred.shape[1] + 1), axis=1)
        return op(D, D_pred)
    elif mode == 'micro':
        return np.sum(op(D, D_pred), axis=1)


@_register("D")
@_reduction
def mean_absolute_error(D, D_pred, mode='macro'):
    return _mean(D, D_pred, lambda X, Y: np.abs(X - Y), mode=mode)


@_register("D")
@_reduction
def mean_squared_error(D, D_pred, mode='macro'):
    return _mean(D, D_pred, lambda X, Y: (X - Y) ** 2, mode=mode)


@_register("D")
@_reduction
@_1d
def zero_one_loss(D, D_pred):
    r"""0/1 loss. It is defined as:

    .. math::

        \text{0/1 loss}(\boldsymbol{u}, \boldsymbol{v}) = \delta(\arg\max(\boldsymbol{u}), \arg\max(\boldsymbol{v}))\text{,}

    where :math:`\delta(\cdot, \cdot)` is the Kronecker delta function.
    """
    return 1 - (np.argmax(D, 1) == np.argmax(D_pred, 1))


@_register("D")
@_reduction
@_1d
def error_probability(D, D_pred):
    r"""Error probability. It is defined as:

    .. math::

        \text{Err. prob.}(\boldsymbol{u}, \boldsymbol{v}) = 1 - u_{\arg\max(\boldsymbol{v})}\text{.}
    """
    return 1 - D[np.arange(D.shape[0]), np.argmax(D_pred, 1)]


@_register("G")
@_reduction
@_1d
def ood_error(G, G_pred):
    mask_ood = np.all(G <= 0., axis=1)
    pred_ood = np.all(G_pred <= 0., axis=1)
    results = np.zeros(G.shape[0], dtype=float)
    results[mask_ood] = ~pred_ood[mask_ood]
    results[~mask_ood] = np.argmax(G_pred[~mask_ood], axis=1) != np.argmax(G[~mask_ood], axis=1)
    return results


@_register("L")
@_reduction
@_1d
def hamming(L, L_pred):
    return np.mean(L != L_pred, 1)


@_register("L", larger=True)
@_reduction
@_1d
def jaccard(L, L_pred):
    return np.sum(np.logical_and(L, L_pred), 1) / (np.sum(np.logical_or(L, L_pred), 1) + EPS)


@_register("L", larger=True)
@_reduction
@_1d
def subset_accuracy(L, L_pred):
    return np.all(L == L_pred, 1).astype(float)


def _calculate_match_m_top_k(D, D_pred, params, mode, top_k_mode='f1_score'):
    if type(params) == int:
        params = [params]
    results = []
    for param in params:
        scores = []
        for d, d_pred in zip(D, D_pred):
            top = set(np.argsort(d)[-param:])
            top_pred = set(np.argsort(d_pred)[-param:])
            intersection = top.intersection(top_pred)
            if mode == 'match_m':
                scores.append(len(intersection) / min(param, len(d)))
            elif mode == 'top_k':
                p = len(intersection) / param
                if top_k_mode == 'precision':
                    scores.append(p)
                    continue
                r = len(intersection) / len(d)
                if top_k_mode == 'recall':
                    scores.append(r)
                    continue
                f1 = 2 * p * r / (p + r) if p + r > 0 else 0
                if top_k_mode == 'f1_score':
                    scores.append(f1)
        results.append(np.average(scores))
    return results[0] if len(results) == 1 else results


@_register("D", larger=True)
def match_m(D, D_pred, m=None):
    if m is None:
        m = [1, 2, 3, 4]
    return _calculate_match_m_top_k(D, D_pred, m, 'match_m')


@_register("D", larger=True)
def top_k(D, D_pred, k=None, mode='f1_score'):
    if k is None:
        k = [1, 2, 3, 4]
    return _calculate_match_m_top_k(D, D_pred, k, 'top_k', mode)


@_register("D", larger=True)
def max_roc_auc(D, D_pred):
    L = np.eye(D.shape[1])[np.argmax(D, 1)]
    L_pred = np.eye(D_pred.shape[1])[np.argmax(D_pred, 1)]
    return roc_auc_score(L.ravel(), L_pred.ravel())


@_register("Y", larger=True)
def precision(y, y_pred):
    return precision_score(y, y_pred, average='macro')


@_register("Y", larger=True)
def specificity(y, y_pred):
    result = 0.
    labels = np.union1d(np.unique(y), np.unique(y_pred))
    for i in labels:
        _, recall, _, _ = precision_recall_fscore_support(
            y==i, y_pred==i, pos_label=True, average=None
        )
        result += recall[0]
    return result / len(labels)


@_register("Y", larger=True)
def sensitivity(y, y_pred):
    return recall_score(y, y_pred, average='macro')


@_register("Y", larger=True)
def youden_index(y, y_pred):
    return sensitivity(y, y_pred) + specificity(y, y_pred) - 1


@_register("Y", larger=True)
def accuracy(y, y_pred):
    return accuracy_score(y, y_pred)


def worst_kl_divergence(D: np.ndarray):
    from pyldl.algorithms.utils import estimate_alpha
    from scipy.special import digamma
    alpha = estimate_alpha(D)
    alpha_sum = np.sum(alpha)
    return np.sum(
        alpha * ((digamma(alpha + 1) - digamma(alpha_sum + 1)) + np.log(len(alpha)))
    ) / alpha_sum



# NEW CONTRIBUTION: Wasserstein metric
def validate_p(p):
    p = float(p)
    if not np.isfinite(p) or p<1:
        raise ValueError(f"p must be finite number >=1, p={p} is invalid")
    return p



def prepare_measure(values,weights,name):
    values = np.asarray(values,dtype=float)
    # in case of wasserstein_nd(...) implementation
    #if values.shape[0]==0:
    #   raise ValueError(f"{name}: empty input")

    if values.ndim != 1 or values.size==0:
        raise ValueError(f"{name}: empty or non-1D input")
    
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name}: All values must be finite")
    
    if weights is None:
        weights = np.full(values.shape[0],1.0/values.shape[0])
    else:
        weights = np.asarray(weights,dtype=float)
        if weights.ndim!=1 or weights.shape[0]!=values.shape[0]:
            raise ValueError(f"{name}: weights must have shape {values.shape[0]}")

        if np.any(weights < 0) or not np.all(np.isfinite(weights)):
            raise ValueError(f"{name}: weights must be finite and non-negative")


        max_w = np.max(weights)
        if max_w<=0:
            raise ValueError(f"{name}: weights must have a positive sum")

        scaled_w = weights / max_w
        total_scaled = np.sum(scaled_w)
        if not np.isfinite(total_scaled) or total_scaled<=0:
            raise ValueError(f"{name}: weights must have a positive sum")
        weights = scaled_w / total_scaled

    return values, weights




def wasserstein_1d(u_values,v_values,u_weights=None,v_weights=None,p=1.0):
    p = validate_p(p)
    u, u_weight = prepare_measure(u_values,u_weights,"u")
    v, v_weight = prepare_measure(v_values,v_weights,"v")

    if u.ndim != 1 or v.ndim != 1:
        raise ValueError("wasserstein_1d needs 1D inputs, use wasserstein_nd instead")

    iu,iv = np.argsort(u,kind="stable"), np.argsort(v,kind="stable")
    u, u_weight = u[iu], u_weight[iu]
    v, v_weight = v[iv], v_weight[iv]

    cu = np.cumsum(u_weight)
    cv = np.cumsum(v_weight)
    cu[-1]=cv[-1]=1.0

    t = np.concatenate(([0.0], np.sort(np.concatenate((cu,cv)))))
    t1 = t[:-1]
    t2 = t[1:]
    mid = (t1+t2)/2

    dt = np.diff(t)

    qu = u[np.minimum(np.searchsorted(cu,mid,side="left"),len(u)-1)]
    qv = v[np.minimum(np.searchsorted(cv,mid,side="left"),len(v)-1)]

    diff = np.abs(qu-qv)
    max_diff = np.max(diff)
    if max_diff == 0.0:
        return 0.0
    scaled_diff = diff / max_diff
    return float(max_diff*np.sum(dt*(scaled_diff**p))**(1.0/p))



@_register("D")
def wasserstein_ld(D,D_pred,p=1,label_positions=None,return_per_sample=False):

    p_val = validate_p(p)
    D_arr = np.asarray(D,dtype=float)
    D_pred_arr = np.asarray(D_pred,dtype=float)

    if D_arr.ndim != 2 or D_pred_arr.ndim != 2:
        raise ValueError("D and D_pred must be 2D arrays")
    if D_arr.shape != D_pred_arr.shape:
        raise ValueError("D and D_pred must be the same shape")
    if D_arr.shape[0]==0 or D_arr.shape[1]==0:
        raise ValueError("D and D_pred must be non-empty")
    if not(np.all(np.isfinite(D_arr)) and np.all(np.isfinite(D_pred_arr))):
        raise ValueError("D and D_pred must contain only finite numbers")

    n_samples,n_labels = D_arr.shape
    if label_positions is None:
        positions = np.arange(n_labels,dtype=float)
    else:
        positions = np.asarray(label_positions,dtype=float)
        if positions.shape != (n_labels,):
            raise ValueError("label_positions must have shape (L,)")
        if not np.all(np.isfinite(positions)):
            raise ValueError("label_positions must contain only finite numbers")

    per_sample = np.empty(n_samples,dtype=float)
    for i in range(n_samples):
        per_sample[i] = wasserstein_1d(
            positions,
            positions,
            u_weights=D_arr[i],
            v_weights=D_pred_arr[i],
            p=p_val
        )

    if return_per_sample:
        return per_sample
    return float(np.mean(per_sample))






_TYPES = "DLGY"
_GROUPED = {p: [[], []] for p in _TYPES}
for name, (prefix, larger) in _METRIC_REGISTRY.items():
    _GROUPED[prefix][1 if larger else 0].append(name)

for prefix, (smaller, larger) in _GROUPED.items():
    globals()[f"{prefix}_METRICS_THE_SMALLER_THE_BETTER"] = tuple(smaller)
    globals()[f"{prefix}_METRICS_THE_LARGER_THE_BETTER"] = tuple(larger)
    globals()[f"{prefix}_METRICS"] = tuple(smaller + larger)

THE_SMALLER_THE_BETTER = tuple(chain.from_iterable(_GROUPED[p][0] for p in _TYPES))
THE_LARGER_THE_BETTER = tuple(chain.from_iterable(_GROUPED[p][1] for p in _TYPES))

NAME_TO_TYPE = {name: prefix for name, (prefix, _) in _METRIC_REGISTRY.items()}


def score(target: np.ndarray, pred: np.ndarray,
          metrics: Optional[list] = None, return_dict: bool = False):
    r"""Evaluate one or more metrics for targets and predictions."""
    if metrics is None:
        metrics = DEFAULT_METRICS
    scores = tuple((eval(i)(target, pred) if isinstance(i, str) else i(target, pred) for i in metrics))
    return dict(zip(metrics, scores)) if return_dict else scores




