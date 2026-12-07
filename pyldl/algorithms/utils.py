from typing import Optional

from fractions import Fraction
from functools import reduce, wraps, singledispatch
from math import gcd

import numpy as np

from scipy.spatial.distance import cdist


EPS = np.finfo(np.float64).eps

DEFAULT_METRICS = ["chebyshev", "clark", "canberra", "kl_divergence", "cosine", "intersection"]

DEFAULT_METRICS_GLD = ['clark', 'mu', 'hamming', 'subset_accuracy', 'spearman', 'kendallT', 'ood_error']


def gammaln(x):
    r"""Compute the natural logarithm of the gamma function using a Lanczos approximation.

    :param x: Input array or tensor.
    :type x: np.ndarray or tensor
    :return: Element-wise log-gamma values.
    :rtype: np.ndarray or tensor
    """
    @singledispatch
    def _log_gamma(x):
        import keras.ops as ops

        coefficients = (
            676.5203681218851, -1259.1392167224028,
            771.32342877765313, -176.61502916214059,
            12.507343278686905, -0.13857109526572012,
            9.9843695780195716e-6, 1.5056327351493116e-7,
        )
        z = x + 7.
        a = ops.ones_like(z) * .99999999999980993
        for i, coefficient in enumerate(coefficients, 1):
            a = a + coefficient / (z + i)
        t = z + 7.5
        result = .5 * ops.log(2. * np.pi) + (z + .5) * ops.log(t) - t + ops.log(a)
        for i in range(8):
            result -= ops.log(x + i)
        return result

    @_log_gamma.register(np.ndarray)
    def _(x: np.ndarray):
        from scipy.special import gammaln
        return gammaln(x)

    return _log_gamma(x)


def digamma(x):
    r"""Approximate the digamma function of an input array or tensor.

    :param x: Input array or tensor.
    :type x: np.ndarray or tensor
    :return: Element-wise digamma values.
    :rtype: np.ndarray or tensor
    """
    @singledispatch
    def _digamma(x):
        import keras.ops as ops

        result = ops.zeros_like(x)
        for _ in range(8):
            mask = x < 8.
            result -= ops.where(mask, 1. / x, 0.)
            x = ops.where(mask, x + 1., x)
        inv = 1. / x
        inv2 = inv * inv
        return result + ops.log(x) - .5 * inv - inv2 * (
            1. / 12. - inv2 * (1. / 120. - inv2 * (1. / 252. - inv2 / 240.))
        )

    @_digamma.register(np.ndarray)
    def _(x: np.ndarray):
        from scipy.special import digamma
        return digamma(x)

    return _digamma(x)


def trigamma(x):
    r"""Compute the trigamma function.

    :param x: Input tensor.
    :type x: tensor
    :return: Element-wise trigamma values.
    :rtype: tensor
    """
    @singledispatch
    def _trigamma(x):
        import keras.ops as ops

        result = ops.zeros_like(x)
        for _ in range(8):
            mask = x < 8.
            result += ops.where(mask, 1. / x**2, 0.)
            x = ops.where(mask, x + 1., x)
        inv = 1. / x
        inv2 = inv * inv
        return result + inv + .5 * inv2 + inv * inv2 * (
            1. / 6. - inv2 * (1. / 30. - inv2 * (1. / 42. - inv2 / 30.))
        )

    @_trigamma.register(np.ndarray)
    def _(x: np.ndarray):
        from scipy.special import polygamma
        return polygamma(1, x)

    return _trigamma(x)


def inv_digamma(y, max_iterations: int = 2):
    r"""Compute the inverse digamma function using Newton iterations.

    :param y: Digamma values.
    :type y: np.ndarray or tensor
    :param max_iterations: Maximum number of Newton iterations, defaults to 2.
    :type max_iterations: int
    :return: Inverse-digamma values.
    :rtype: np.ndarray or tensor
    """
    @singledispatch
    def _inverse(y):
        import keras.ops as ops

        x = ops.where(y >= -2.22, ops.exp(y) + .5, -1. / (y + np.euler_gamma))
        for _ in range(max_iterations):
            x -= (digamma(x) - y) / trigamma(x)
        return x

    @_inverse.register(np.ndarray)
    def _(y: np.ndarray):
        x = np.where(y >= -2.22, np.exp(y) + .5, -1. / (y + np.euler_gamma))
        for _ in range(max_iterations):
            x -= (digamma(x) - y) / trigamma(x)
        return x

    return _inverse(y)


def betainc(alpha, beta, x):
    r"""Compute the regularized incomplete beta function.

    :param alpha: First beta-shape parameter.
    :type alpha: np.ndarray or tensor
    :param beta: Second beta-shape parameter.
    :type beta: np.ndarray or tensor
    :param x: Evaluation points.
    :type x: np.ndarray or tensor
    :return: Beta cumulative distribution values.
    :rtype: np.ndarray or tensor
    """
    @singledispatch
    def _beta_cdf(alpha, beta, x):
        import keras.ops as ops
        def _beta_continued_fraction(alpha, beta, x, max_iter=100):
            dtype = alpha.dtype
            beta = ops.cast(beta, dtype)
            x = ops.cast(x, dtype)
            tiny = ops.cast(np.finfo(np.float32).tiny, dtype)
            qab = alpha + beta
            qap = alpha + 1.
            qam = alpha - 1.
            c = ops.ones_like(x)
            d = 1. - qab * x / qap
            d = ops.where(ops.abs(d) < tiny, tiny, d)
            d = 1. / d
            result = d
            for iteration in range(1, max_iter + 1):
                iteration = ops.cast(iteration, dtype)
                doubled = 2. * iteration
                coefficient = iteration * (beta - iteration) * x / (
                    (qam + doubled) * (alpha + doubled)
                )
                d = 1. + coefficient * d
                d = ops.where(ops.abs(d) < tiny, tiny, d)
                c = 1. + coefficient / c
                c = ops.where(ops.abs(c) < tiny, tiny, c)
                d = 1. / d
                result = result * d * c
                coefficient = -(alpha + iteration) * (qab + iteration) * x / (
                    (alpha + doubled) * (qap + doubled)
                )
                d = 1. + coefficient * d
                d = ops.where(ops.abs(d) < tiny, tiny, d)
                c = 1. + coefficient / c
                c = ops.where(ops.abs(c) < tiny, tiny, c)
                d = 1. / d
                result = result * d * c
            return result

        dtype = alpha.dtype
        beta = ops.cast(beta, dtype)
        x = ops.cast(x, dtype)
        epsilon = ops.cast(np.finfo(np.float32).eps, dtype)
        safe_x = ops.clip(x, epsilon, 1. - epsilon)
        log_scale = (
            gammaln(alpha + beta) - gammaln(alpha) - gammaln(beta)
            + alpha * ops.log(safe_x) + beta * ops.log(1. - safe_x)
        )
        scale = ops.exp(log_scale)
        direct = scale * _beta_continued_fraction(alpha, beta, safe_x) / alpha
        reflected = 1. - scale * _beta_continued_fraction(beta, alpha, 1. - safe_x) / beta
        threshold = (alpha + 1.) / (alpha + beta + 2.)
        result = ops.clip(ops.where(safe_x < threshold, direct, reflected), 0., 1.)
        return ops.where(x <= 0., 0., ops.where(x >= 1., 1., result))

    @_beta_cdf.register(np.ndarray)
    def _(alpha: np.ndarray, beta: np.ndarray, x: np.ndarray):
        from scipy.special import betainc
        return betainc(alpha, beta, x)

    return _beta_cdf(alpha, beta, x)


def _clip(func):

    @singledispatch
    def _wrapper(D, D_pred, **kwargs):
        import keras.ops as ops
        D = ops.clip(D, EPS, 1.)
        D_pred = ops.clip(D_pred, EPS, 1.)
        return func(D, D_pred, **kwargs)

    @_wrapper.register(np.ndarray)
    def _(D: np.ndarray, D_pred: np.ndarray, **kwargs):
        D = np.clip(D, EPS, 1.)
        D_pred = np.clip(D_pred, EPS, 1.)
        return func(D, D_pred, **kwargs)

    @wraps(func)
    def wrapper(*args, **kwargs):
        return _wrapper(*args, **kwargs)
    return wrapper


def _reduction(func):
    @wraps(func)
    def _wrapper(*args, reduction=np.average, **kwargs):
        results = func(*args, **kwargs)
        return reduction(results) if reduction is not None else results
    return _wrapper


def _1d(func):

    @singledispatch
    def _wrapper(X, Y=None, **kwargs):
        import keras.ops as ops
        if len(ops.shape(X)) != 1:
            return func(X, Y, **kwargs)
        X = ops.expand_dims(X, axis=0)
        if Y is not None:
            Y = ops.expand_dims(Y, axis=0)
        results = func(X, Y, **kwargs)
        return ops.squeeze(results, axis=0)

    @_wrapper.register(np.ndarray)
    def _(X: np.ndarray, Y: Optional[np.ndarray] = None, **kwargs):
        if len(np.shape(X)) != 1:
            return func(X, Y, **kwargs)
        X = np.expand_dims(X, axis=0)
        if Y is not None:
            Y = np.expand_dims(Y, axis=0)
        results = func(X, Y, **kwargs)
        return np.squeeze(results, axis=0)

    @wraps(func)
    def wrapper(*args, **kwargs):
        return _wrapper(*args, **kwargs)
    return wrapper


@_reduction
@_clip
@_1d
def kl_divergence(D, D_pred):
    r"""Kullback-Leibler divergence. It is defined as:

    .. math::

        \text{KLD}(\boldsymbol{u}, \boldsymbol{v}) = \sum^c_{j=1}u_j \ln \frac{u_j}{v_j}\text{.}
    """
    return np.sum(D * (np.log(D) - np.log(D_pred)), 1)


def kl_divergence_with_grad(D: np.ndarray, D_pred: np.ndarray):
    D, inside = np.clip(D, EPS, 1.), (D_pred > EPS) & (D_pred < 1.)
    return kl_divergence(D, D_pred), np.where(inside, -D / np.clip(D_pred, EPS, 1.), 0.)


def mean_squared_error_with_grad(D: np.ndarray, D_pred: np.ndarray):
    return np.mean((D_pred - D) ** 2), 2. * (D_pred - D) / D_pred.shape[1]


def soft_thresholding(A: np.ndarray, tau: float) -> np.ndarray:
    r"""Soft thresholding operation.
    It is defined as :math:`\text{soft}(\boldsymbol{A}, \tau) = \text{sgn}(\boldsymbol{A}) \odot \max\lbrace \lvert \boldsymbol{A} \rvert - \tau, 0 \rbrace`,
    where :math:`\odot` denotes element-wise multiplication.

    :param A: Matrix :math:`\boldsymbol{A}`.
    :type A: np.ndarray
    :param tau: :math:`\tau`.
    :type tau: float
    :return: The result of soft thresholding operation.
    :rtype: np.ndarray
    """
    return np.sign(A) * np.maximum(np.abs(A) - tau, 0.)


def svt(A: np.ndarray, tau: float) -> np.ndarray:
    r"""Singular value thresholding (SVT) is proposed in paper :cite:`2010:cai`.

    The solution to the optimization problem
    :math:`\mathop{\arg\min}_{\boldsymbol{X}} \Vert \boldsymbol{X} - \boldsymbol{A} \Vert_\text{F}^2 + \tau \Vert \boldsymbol{X} \Vert_{\ast}`
    is given by :math:`\boldsymbol{U} \max \lbrace \boldsymbol{\Sigma} - \tau, 0 \rbrace \boldsymbol{V}^\top`,
    where :math:`\boldsymbol{A} = \boldsymbol{U} \boldsymbol{\Sigma} \boldsymbol{V}^\top` is the singular value decomposition of matrix :math:`\boldsymbol{A}`.

    :param A: Matrix :math:`\boldsymbol{A}`.
    :type A: np.ndarray
    :param tau: :math:`\tau`.
    :type tau: float
    :return: The solution to the optimization problem.
    :rtype: np.ndarray
    """
    U, S, VT = np.linalg.svd(A, full_matrices=False)
    S_thresh = np.maximum(S - tau, 0.)
    return U @ np.diag(S_thresh) @ VT


def solvel21(A: np.ndarray, tau: float) -> np.ndarray:
    r"""This approach is proposed in paper :cite:`2014:chen`.

    The solution to the optimization problem
    :math:`\mathop{\arg\min}_{\boldsymbol{X}} \Vert \boldsymbol{X} - \boldsymbol{A} \Vert_\text{F}^2 + \tau \Vert \boldsymbol{X} \Vert_{2,1}`
    is given by the following formula:

    .. math::

        \vec{x}_{\bullet j}^{\ast} = \left\{
        \begin{aligned}
        & \frac{\Vert \vec{a}_{\bullet j} \Vert - \tau}{\Vert \vec{a}_{\bullet j} \Vert} \vec{a}_{\bullet j}, & \tau \le \Vert \vec{a}_{\bullet j} \Vert \\
        & 0, & \text{otherwise}
        \end{aligned}
        \right.\text{.}

    where :math:`\vec{x}_{\bullet j}` is the :math:`j`-th column of matrix :math:`\boldsymbol{X}`,
    and :math:`\vec{a}_{\bullet j}` is the :math:`j`-th column of matrix :math:`\boldsymbol{A}`.

    :param A: Matrix :math:`\boldsymbol{A}`.
    :type A: np.ndarray
    :param tau: :math:`\tau`.
    :type tau: float
    :return: The solution to the optimization problem.
    :rtype: np.ndarray
    """
    norms = np.sqrt(np.sum(A**2, axis=0)).reshape(1, -1)
    return np.where(norms > tau, ((norms - tau) / norms) * A, 0.)


def normalize(D: np.ndarray) -> np.ndarray:
    r"""Normalize each row of a matrix to sum to one.

    :param D: Input matrix.
    :type D: np.ndarray
    :return: Row-normalized matrix.
    :rtype: np.ndarray
    """
    return D / np.sum(D, axis=1, keepdims=True)


def proj(D: np.ndarray) -> np.ndarray:
    r"""This approach is proposed in paper :cite:`2016:condat`.

    :param D: Input matrix.
    :type D: np.ndarray
    :return: The projection onto the probability simplex.
    :rtype: np.ndarray
    """
    X = -np.sort(-D, axis=1)
    Xtmp = (np.cumsum(X, axis=1) - 1) / np.arange(1, D.shape[1] + 1)
    rho = np.sum(X > Xtmp, axis=1) - 1
    theta = Xtmp[np.arange(D.shape[0]), rho]
    return np.maximum(D - theta[:, np.newaxis], 0)


def hamilton(D, k):
    a = D * k
    b = np.floor(a).astype(np.int64)
    remainder = a - b
    deficit = k - np.sum(b, axis=1)
    rank = np.argsort(np.argsort(-remainder, axis=1), axis=1)
    bonus = (rank < deficit[:, None]).astype(np.int64)
    return (b + bonus) / k


def locass_proj(D, codebook):
    positive = np.asarray(codebook)[np.asarray(codebook) > np.finfo(np.float32).eps]
    if positive.size == 0:
        return np.asarray(D).copy()
    fractions = [Fraction(float(value)).limit_denominator(10000)
                 for value in positive]
    denominator = reduce(
        lambda x, y: x * y // gcd(x, y),
        (value.denominator for value in fractions), 1
    )
    if denominator > 10000:
        return np.asarray(D).copy()
    ticks = [value.numerator * (denominator // value.denominator)
             for value in fractions]
    delta = reduce(gcd, ticks) / denominator
    k = int(np.round(1. / delta))
    if k < 1 or k > 10000:
        return np.asarray(D).copy()
    return hamilton(D, k)


def waterfill_proj(T: np.ndarray, L: np.ndarray, U: np.ndarray) -> np.ndarray:
    r"""Project each row of a matrix onto the box-constrained probability simplex by water-filling.

    The projection is :math:`\mathrm{clip}(\theta\boldsymbol{t}, \boldsymbol{l}, \boldsymbol{u})` with :math:`\theta` chosen so that it sums to one, which minimizes :math:`\text{KLD}(\boldsymbol{t}, \cdot)` over :math:`\{\boldsymbol{y} \in \Delta^{c-1} : \boldsymbol{l} \le \boldsymbol{y} \le \boldsymbol{u}\}`.

    :param T: Input matrix with positive rows summing to one.
    :type T: np.ndarray
    :param L: Lower bounds.
    :type L: np.ndarray
    :param U: Upper bounds.
    :type U: np.ndarray
    :return: The projection onto the box-constrained probability simplex.
    :rtype: np.ndarray
    """
    B = np.sort(np.concatenate([L / T, U / T], axis=-1), axis=-1)
    S = np.clip(B[..., :, None] * T[..., None, :], L[..., None, :], U[..., None, :]).sum(-1)
    k = np.argmax(S >= 1., axis=-1)[..., None]
    b1, s1 = np.take_along_axis(B, k, -1), np.take_along_axis(S, k, -1)
    b0, s0 = np.take_along_axis(B, np.maximum(k - 1, 0), -1), np.take_along_axis(S, np.maximum(k - 1, 0), -1)
    theta = b1 - (s1 - 1.) * (b1 - b0) / np.where(s1 > s0, s1 - s0, 1.)
    return np.clip(theta * T, L, U)


def softmax(D: np.ndarray) -> np.ndarray:
    r"""Apply the softmax function to each row of a matrix.

    :param D: Input matrix.
    :type D: np.ndarray
    :return: Row-wise softmax values.
    :rtype: np.ndarray
    """
    from scipy.special import softmax as scipy_softmax
    return scipy_softmax(D, axis=1)


def _sparsemax_threshold(X, axis=-1):
    import keras.ops as ops
    z_sorted = ops.flip(ops.sort(X, axis=axis), axis=axis)
    z_cumsum = ops.cumsum(z_sorted, axis=axis)
    c = X.shape[axis]
    k = ops.cast(ops.arange(1, c + 1), dtype=X.dtype)
    shape = [1] * len(X.shape)
    shape[axis] = -1
    k = ops.reshape(k, shape)
    condition = z_sorted > (z_cumsum - 1.0) / k
    rho = ops.sum(ops.cast(condition, dtype=X.dtype), axis=axis, keepdims=True)
    tau = (ops.sum(z_sorted * ops.cast(condition, X.dtype), axis=axis, keepdims=True) - 1.0) / rho
    return tau


def sparsemax(X, axis=-1):
    import keras.ops as ops

    @ops.custom_gradient
    def apply(X):
        tau = ops.stop_gradient(_sparsemax_threshold(X, axis=axis))
        Y = ops.relu(X - tau)

        def grad_fn(*args, upstream=None):
            dY = args[-1] if upstream is None else upstream
            supp = ops.cast(Y > 0, dtype=dY.dtype)
            supp_sum = ops.sum(supp, axis=axis, keepdims=True)
            q = ops.sum(dY * supp, axis=axis, keepdims=True) / (supp_sum + 1e-12)
            return (dY - q) * supp

        return Y, grad_fn

    return apply(X)


def _entmax15_threshold(X, axis=-1, n_iter=50):
    import keras.ops as ops
    max_val = ops.max(X, axis=axis, keepdims=True)
    X_shifted = X - max_val
    tau_lo = ops.min(X_shifted, axis=axis, keepdims=True) - 1.0
    tau_hi = ops.max(X_shifted, axis=axis, keepdims=True)

    def f(tau):
        p = ops.relu((X_shifted - tau) / 2.0)
        return ops.sum(ops.square(p), axis=axis, keepdims=True) - 1.0

    for _ in range(n_iter):
        tau_mid = (tau_lo + tau_hi) / 2.0
        f_mid = f(tau_mid)
        tau_lo = ops.where(f_mid > 0, tau_mid, tau_lo)
        tau_hi = ops.where(f_mid > 0, tau_hi, tau_mid)

    return (tau_lo + tau_hi) / 2.0, X_shifted


def entmax15(X, axis=-1):
    import keras.ops as ops

    @ops.custom_gradient
    def apply(X):
        tau, X_shifted = _entmax15_threshold(X, axis=axis)
        tau = ops.stop_gradient(tau)
        s = ops.relu((X_shifted - tau) / 2.0)
        Y = ops.square(s)

        def grad_fn(*args, upstream=None):
            dY = args[-1] if upstream is None else upstream
            s_sum = ops.sum(s, axis=axis, keepdims=True)
            q = ops.sum(dY * s, axis=axis, keepdims=True) / (s_sum + 1e-12)
            return (dY - q) * s

        return Y, grad_fn

    return apply(X)


def shannon_entropy(D: np.ndarray):
    r"""Compute the Shannon entropy of a label distribution matrix.

    :param D: Label distribution matrix.
    :type D: np.ndarray
    :return: Shannon entropy.
    :rtype: float
    """
    return -np.sum(D * np.log(D + EPS))


def estimate_alpha(D, max_iterations: int = 100, convergence_criterion=1e-7):
    r"""Estimate Dirichlet concentration parameters from label distributions.

    :param D: Label distribution matrix.
    :type D: np.ndarray or tensor
    :param max_iterations: Maximum number of fixed-point iterations, defaults to 100.
    :type max_iterations: int
    :param convergence_criterion: Convergence threshold, defaults to 1e-7.
    :type convergence_criterion: float
    :return: Estimated Dirichlet concentration vector.
    :rtype: np.ndarray or tensor
    """
    @singledispatch
    def _estimate(D):
        import keras.ops as ops

        log_p_bar = ops.mean(ops.log(D), axis=0)
        alpha = ops.ones_like(log_p_bar)
        i = ops.zeros((), dtype="int32")

        def cond(i, _):
            return i < max_iterations

        def body(i, alpha):
            alpha0 = ops.sum(alpha)
            y = digamma(alpha0) + log_p_bar
            alpha_new = inv_digamma(y, max_iterations=0)
            diff = ops.max(ops.abs(alpha_new - alpha))
            alpha = ops.clip(
                ops.where(diff < convergence_criterion, alpha, alpha_new),
                EPS,
                1e7
            )
            return i + 1, alpha

        _, alpha = ops.while_loop(
            cond,
            body,
            (i, alpha),
            maximum_iterations=max_iterations
        )
        return alpha

    @_estimate.register(np.ndarray)
    def _(D: np.ndarray):
        from scipy.special import digamma

        log_D_bar = np.mean(np.log(D + EPS), axis=0)
        alpha = np.ones(D.shape[1], dtype=np.float64)

        for _ in range(max_iterations):
            alpha0 = np.sum(alpha)
            y = digamma(alpha0) + log_D_bar
            alpha_new = inv_digamma(y)

            if np.max(np.abs(alpha_new - alpha)) < convergence_criterion:
                return alpha_new
            alpha = alpha_new

        return alpha

    return _estimate(D)


def binaryzation(D: np.ndarray, method='threshold', param: any = None) -> np.ndarray:
    r"""Transform label distribution matrix to logical label matrix.

    :param D: Label distribution matrix (shape: :math:`[n, c]`).
    :type D: np.ndarray
    :param method: Type of binaryzation method, defaults to 'threshold'. The options are 'threshold' and 'topk', which can refer to:

        .. bibliography:: bib/ldl/references.bib
            :filter: False
            :labelprefix: BIN-
            :keyprefix: bin-

            2024:kou

    :type method: {'threshold', 'topk'}, optional
    :param param: Parameter of binaryzation method, defaults to None. If None, the default value is .5 for 'threshold' and :math:`\lfloor c / 2 \rfloor` for 'topk'.
    :type param: any, optional
    :return: Logical label matrix (shape: :math:`[n, c]`).
    :rtype: np.ndarray
    """
    r = np.argsort(np.argsort(D))

    if method == 'threshold':
        if param is None:
            param = .5
        elif not isinstance(param, float) or param < 0. or param >= 1.:
            raise ValueError("Invalid param, when method is 'threshold', "
                             "param should be a float in the range [0, 1).")
        b = np.sort(D.T, axis=0)[::-1]
        cs = np.cumsum(b, axis=0)
        m = np.argmax(cs >= param, axis=0)
        return np.where(r >= D.shape[1] - m.reshape(-1, 1) - 1, 1, 0)

    elif method == 'topk':
        if param is None:
            param = D.shape[1] // 2
        elif not isinstance(param, int) or param < 1 or param >= D.shape[1]:
            raise ValueError("Invalid param, when method is 'topk', "
                             "param should be an integer in the range [1, number_of_labels).")
        return np.where(r >= D.shape[1] - param, 1, 0)

    else:
        raise ValueError("Invalid method, which should be 'threshold' or 'topk'.")


@_1d
def pairwise_euclidean(X, Y=None):
    r"""Compute pairwise Euclidean distances between rows of two matrices.

    :param X: First input matrix.
    :type X: np.ndarray
    :param Y: Second input matrix; if None, use ``X``, defaults to None.
    :type Y: np.ndarray or None
    :return: Pairwise Euclidean distance matrix.
    :rtype: np.ndarray
    """

    @singledispatch
    def _pairwise(X, Y):
        import keras.ops as ops
        return ops.sqrt(ops.sum((X[:, None] - Y[None, :])**2, axis=2) + EPS)

    @_pairwise.register(np.ndarray)
    def _(X: np.ndarray, Y: np.ndarray):
        return cdist(X, Y)

    Y = X if Y is None else Y
    return _pairwise(X, Y)


@_1d
def pairwise_cosine(X, Y=None, mode: str = 'similarity'):
    r"""Compute pairwise cosine similarities or distances between rows of two matrices.

    :param X: First input matrix.
    :type X: np.ndarray
    :param Y: Second input matrix; if None, use ``X``, defaults to None.
    :type Y: np.ndarray or None
    :param mode: Return mode, either ``'similarity'`` or ``'distance'``, defaults to ``'similarity'``.
    :type mode: {'similarity', 'distance'}
    :return: Pairwise cosine similarity or distance matrix.
    :rtype: np.ndarray
    """

    @singledispatch
    def _pairwise(X, Y):
        import keras.ops as ops
        X_norm = X / ops.sqrt(ops.sum(X**2, axis=1, keepdims=True))
        Y_norm = Y / ops.sqrt(ops.sum(Y**2, axis=1, keepdims=True))
        similarity = ops.matmul(X_norm, ops.transpose(Y_norm))
        return similarity

    @_pairwise.register(np.ndarray)
    def _(X: np.ndarray, Y: np.ndarray):
        return 1 - cdist(X, Y, 'cosine')

    Y = X if Y is None else Y
    similarity = _pairwise(X, Y)
    return 1 - similarity if mode == 'distance' else similarity


@_1d
def pairwise_pearsonr(X, Y=None):
    r"""Compute pairwise Pearson correlation coefficients between rows of two matrices.

    :param X: First input matrix.
    :type X: np.ndarray
    :param Y: Second input matrix; if None, use ``X``, defaults to None.
    :type Y: np.ndarray or None
    :return: Pairwise Pearson correlation matrix.
    :rtype: np.ndarray
    """

    @singledispatch
    def _pairwise(X, Y):
        import keras.ops as ops
        X_centered = X - ops.mean(X, axis=1, keepdims=True)
        Y_centered = Y - ops.mean(Y, axis=1, keepdims=True)
        cov = ops.matmul(X_centered, ops.transpose(Y_centered))
        X_std = ops.sqrt(ops.sum(X_centered**2, axis=1, keepdims=True))
        Y_std = ops.sqrt(ops.sum(Y_centered**2, axis=1, keepdims=True))
        return cov / ops.matmul(X_std, ops.transpose(Y_std))

    @_pairwise.register(np.ndarray)
    def _(X: np.ndarray, Y: np.ndarray):
        return 1 - cdist(X, Y, 'correlation')

    Y = X if Y is None else Y
    return _pairwise(X, Y)


def kernel(X, Y=None, gamma: Optional[float] = None):
    r"""Compute an RBF kernel matrix between rows of two matrices.

    :param X: First input matrix.
    :type X: np.ndarray
    :param Y: Second input matrix; if None, use ``X``, defaults to None.
    :type Y: np.ndarray or None
    :param gamma: RBF kernel coefficient; if None, estimate it from pairwise distances, defaults to None.
    :type gamma: float or None
    :return: RBF kernel matrix.
    :rtype: np.ndarray
    """
    from sklearn.metrics.pairwise import rbf_kernel
    Y = X if Y is None else Y
    if gamma is None:
        gamma = 1. / (2. * np.mean(pairwise_euclidean(X, Y)) ** 2)
    return rbf_kernel(X, Y, gamma=gamma)


def non_diagonal(X):
    r"""Set the diagonal entries of a square matrix to zero.

    :param X: Input square matrix.
    :type X: np.ndarray
    :return: Matrix with zero diagonal.
    :rtype: np.ndarray
    """

    @singledispatch
    def _non_diagonal(X):
        import keras.ops as ops
        return  X * (1 - ops.eye(ops.shape(X)[0], dtype=X.dtype))

    @_non_diagonal.register(np.ndarray)
    def _(X: np.ndarray):
        return X - np.diag(np.diag(X))

    return _non_diagonal(X)


def copy_model(model):
    from copy import deepcopy
    clone = object.__new__(type(model))
    clone.__dict__.update(deepcopy(model.__dict__, {id(model): clone}))
    return clone
