"""
ADMM with primal linearization for Group Lasso.
"""

import time
import numpy as np
from utils import generate_data, compute_relative_error, compute_sparsity_ratio


def solve_group_lasso_admm_primal_linearized(x_init, A, b, regularization_param, return_history=False):
    tol = 1e-1
    max_iter = 10000
    lambda_val = regularization_param * 1e3
    tau = 1
    sigma = 64
    n, l = x_init.shape
    z = np.zeros((n, l))
    x = x_init.copy()
    y = x_init.copy()

    AtA = A.T @ A
    Atb = A.T @ b
    L = np.linalg.norm(A, 2)**2
    step_size = 1.0 / L

    obj_history = []

    for iteration in range(max_iter):
        prev = x.copy()

        x = y - z/sigma
        row_norms = np.sqrt(np.sum(x**2, axis=1))
        denom = np.copy(row_norms)
        denom[denom == 0] = 1e-16
        s = 1 - (lambda_val/sigma) / denom
        s[s < 0] = 0
        x = (s[:, None]) * x

        grad_y = AtA @ y - Atb - z + sigma*(y - x)
        y = y - step_size * grad_y

        z = z + tau * sigma * (x - y)

        row_norms_current = np.sqrt(np.sum(x**2, axis=1))
        objective = 0.5 * np.linalg.norm(A @ x - b, 'fro')**2 + regularization_param * np.sum(row_norms_current)
        obj_history.append(objective)

        if np.linalg.norm(prev - x, 'fro') < tol:
            if lambda_val == regularization_param:
                break
            lambda_val = lambda_val / 10
            tol = tol / 100

    if return_history:
        return x, iteration, objective, obj_history 
    return x, iteration, objective


if __name__ == "__main__":
    A, b, u = generate_data()
    regularization_param = 1e-2
    x_init = np.random.randn(*u.shape)
    
    start_time = time.time()
    x_sol, iter_count, final_obj, obj_history = solve_group_lasso_admm_primal_linearized(x_init, A, b, regularization_param, return_history=True)
    elapsed_time = time.time() - start_time
    
    sparsity = compute_sparsity_ratio(x_sol)
    rel_error = compute_relative_error(x_sol, u)
    
    print(f'ADMM-Primal: time={elapsed_time:.2f}s, iter={iter_count}, obj={final_obj:.5E}, sparsity={sparsity:.3f}, error={rel_error:.2E}')
