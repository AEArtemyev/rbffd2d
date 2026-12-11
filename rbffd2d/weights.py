"""Polynomially augmented RBF-FD weights."""

from numbers import Integral

import numpy as np

from .neighbors import find_neighbors, _points, _search_tree, _neighbor_ids
from .polynomials import eval_monomial_deriv, get_poly, monomial_exponents
from .stencil import get_poly_order


# Kernel method and derivative orders in the default column order.
OPERATORS = (
    ("f", 0, 0),
    ("dx", 1, 0),
    ("dy", 0, 1),
    ("dxx", 2, 0),
    ("dyy", 0, 2),
    ("dxy", 1, 1),
)


def _normalize_operators(operators):
    message = "operators must be a nonempty iterable of nonnegative integer pairs"
    try:
        pairs = [tuple(pair) for pair in operators]
    except TypeError as error:
        raise ValueError(message) from error
    if not pairs:
        raise ValueError(message)

    orders = []
    for pair in pairs:
        if len(pair) != 2:
            raise ValueError(message)
        for order in pair:
            if isinstance(order, bool) or not isinstance(order, Integral) or order < 0:
                raise ValueError(message)
        a, b = pair
        orders.append((int(a), int(b)))
    return orders


def _poly_data(degree, operators=None):
    exps = monomial_exponents(degree)
    if operators is None:
        operators = [(a, b) for _, a, b in OPERATORS]
    else:
        required_degree = max(a + b for a, b in operators)
        if degree < required_degree:
            raise ValueError(f"polynomial degree must be at least {required_degree} for operators")
    columns = []
    for a, b in operators:
        columns.append(eval_monomial_deriv(exps, 0, 0, a, b))
    return exps, np.column_stack(columns)


def _kernel_derivative_columns(x, y, rbf, operators):
    derivative = getattr(rbf, "derivative", None)
    if not callable(derivative):
        raise ValueError("operators requires a kernel with derivative(x, y, a, b)")

    columns = []
    for a, b in operators:
        try:
            values = derivative(x, y, a, b)
        except NotImplementedError as error:
            raise ValueError(f"kernel does not support derivative ({a}, {b})") from error
        invalid = np.flatnonzero(~np.isfinite(values))
        if len(invalid) > 0:
            i = invalid[0]
            raise ValueError(
                f"nonfinite kernel derivative ({a}, {b}) at stencil offset ({x[i]}, {y[i]})"
            )
        columns.append(values)
    return np.column_stack(columns)


def _solve_weights(points, rbf, poly_matrix, poly_rhs, operators=None):
    x, y = points.T
    phi = rbf.f(x[:, None]-x, y[:, None]-y)
    if operators is None:
        kernel_rhs = np.column_stack([getattr(rbf, name)(-x, -y) for name, _, _ in OPERATORS])
    else:
        kernel_rhs = _kernel_derivative_columns(-x, -y, rbf, operators)
    if not all(np.all(np.isfinite(a)) for a in (phi, kernel_rhs, poly_matrix, poly_rhs)):
        raise ValueError("nonfinite RBF-FD system")

    # Balance the blocks without changing the weights or regularizing the system.
    rbf_scale = np.max(np.abs(phi))
    poly_scale = np.max(np.abs(poly_matrix), axis=0)
    if np.any(poly_scale == 0):
        raise np.linalg.LinAlgError("zero polynomial block scale")
    # A zero RBF block can still give an invertible augmented system.
    if rbf_scale == 0:
        rbf_scale = 1.0
    scaled_poly = poly_matrix / poly_scale
    nm = poly_matrix.shape[1]
    matrix = np.block([
        [phi / rbf_scale, scaled_poly],
        [scaled_poly.T, np.zeros((nm, nm))],
    ])
    rhs = np.vstack((kernel_rhs / rbf_scale, poly_rhs / poly_scale[:, None]))
    return np.linalg.solve(matrix, rhs)[:len(points)]


def compute_weights(points, col_point, rbf, poly_order=2, *, operators=None):
    """Return weights on an explicit stencil at col_point, one column per operator.

    points has shape (N, 2), col_point has shape (2,). By default the six
    columns are [f, dx, dy, dxx, dyy, dxy]. To select columns, pass a nonempty
    iterable of (a, b) pairs for derivatives of order a in x and b in y.
    Columns follow the supplied order. For polynomial reproduction,
    poly_order must be at least max(a + b) for explicit operators. The kernel's
    derivative(x, y, a, b) must be finite at every offset, including zero when
    the stencil contains col_point. The rbf2d kernels implement orders up to four.

    Unsupported or nonfinite derivatives and nonfinite systems raise
    ValueError. Rank-deficient polynomial blocks and singular systems raise
    numpy.linalg.LinAlgError. No neighbor search or expansion is performed.
    """
    points = _points(points, "points")
    col_point = np.asarray(col_point, dtype=np.float64)
    if col_point.shape != (2,) or not np.all(np.isfinite(col_point)):
        raise ValueError("col_point must be a finite array with shape (2,)")
    if operators is not None:
        operators = _normalize_operators(operators)
    exps, poly_rhs = _poly_data(poly_order, operators)
    points = points - col_point
    poly_matrix = get_poly(*points.T, exps)
    if len(points) < len(exps) or np.linalg.matrix_rank(poly_matrix) < len(exps):
        raise np.linalg.LinAlgError("rank-deficient polynomial block on the given stencil")
    return _solve_weights(points, rbf, poly_matrix, poly_rhs, operators)


def build_weights(nodes, rbf, search_mode="polyOrder", stencil_size=15,
                  poly_order=2, rho=2.5, *, tol=1e-6, search_data=None, tree=None,
                  domain=None, operators=None):
    """Return (neighbors, weights) at nodes, searching in search_data.

    Pass tree to reuse a cKDTree instead of supplying search_data. The same
    tree is used for initial search and expansion. Do not modify the tree's
    underlying coordinates. If neither is given or search_data is empty,
    search among nodes. Indices refer to search_data or tree.data.
    Each weights[i] has one row per neighbor. By default the six columns are
    [f, dx, dy, dxx, dyy, dxy]. Pass operators as in compute_weights to select
    columns by (a, b) in the requested order. With explicit operators, the
    degree must be at least max(a + b) for every stencil. In mode 'stencilSize',
    choose the degree from the initial neighbor count. In 'polyOrder', use
    poly_order. Expand rank-deficient stencils by complete distance
    shells, keeping the degree fixed. Raise numpy.linalg.LinAlgError if all
    search points are exhausted or the full system is singular. Unsupported
    or nonfinite kernel derivatives raise ValueError.
    With domain (a shapely.Polygon), both initial search and expansion use
    only nodes directly visible from each query, including boundary contacts.
    Too few initial visible nodes raise ValueError; exhaustion during rank
    recovery raises numpy.linalg.LinAlgError. RBFs and derivatives retain
    Euclidean distances. See find_neighbors for domain validation and reuse.
    """
    nodes = _points(nodes, "nodes")
    if operators is not None:
        operators = _normalize_operators(operators)
    tree = _search_tree(nodes, search_data, tree)
    search = tree.data
    neighbors = find_neighbors(
        nodes, usage=search_mode, stencil_size=stencil_size,
        poly_order=poly_order, rho=rho, tol=tol, tree=tree, domain=domain,
    )
    weights = []
    poly_data = {}
    for i, ids in enumerate(neighbors):
        degree = get_poly_order(len(ids), 2, rho) if search_mode == "stencilSize" else poly_order
        if degree not in poly_data:
            poly_data[degree] = _poly_data(degree, operators)
        exps, poly_rhs = poly_data[degree]
        while True:
            points = search[ids] - nodes[i]
            poly_matrix = get_poly(*points.T, exps)
            if np.linalg.matrix_rank(poly_matrix) == len(exps):
                break
            if len(ids) == len(search):
                raise np.linalg.LinAlgError(
                    f"rank-deficient polynomial block at query {i}: search points exhausted"
                )
            expanded = _neighbor_ids(nodes[i], tree, len(ids)+1, tol, domain)
            if len(expanded) <= len(ids):
                raise np.linalg.LinAlgError(
                    f"rank-deficient polynomial block at query {i}: "
                    "visible search points exhausted"
                )
            ids = expanded
        neighbors[i] = ids
        try:
            weights.append(_solve_weights(points, rbf, poly_matrix, poly_rhs, operators))
        except (ValueError, np.linalg.LinAlgError) as error:
            raise type(error)(f"{error} at query {i}") from error
    return neighbors, weights
