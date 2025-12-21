"""
Augmented Lagrangian Method for dual formulation of Group Lasso.
"""

import time
import numpy as np
from utils import generate_data, compute_relative_error, compute_sparsity_ratio


def solve_group_lasso_alm_dual(x_init, A, b, regularization_param, return_history=False):
    tol = 1e-1
    max_iter = 30000
    lambda_val = regularization_param * 1000
    rho = 1
    eta_param = 0.125
    sigma_init = 1e-2
    sigma = sigma_init
    m, l = b.shape
    z = np.zeros((m, l))
    w = x_init.copy()
    x = x_init.copy()
    inner_max = 2

    obj_history = []
    for iteration in range(max_iter):
        prev = x.copy()
        
        for _ in range(inner_max):
            s = x + sigma * (A.T @ z - w)
            z = z - eta_param * (z - b + A @ s)
            w = w + eta_param * s
            t = np.sqrt(np.sum(w**2, axis=1))
            idx = (t > lambda_val)
            if np.any(idx):
                w[idx, :] = lambda_val * w[idx, :] / t[idx][:, None]

        x = x + sigma * (A.T @ z - w)
        sigma = rho * sigma

        row_norms_current = np.sqrt(np.sum(x**2, axis=1))
        objective = 0.5 * np.linalg.norm(A @ x - b, 'fro')**2 + regularization_param * np.sum(row_norms_current)
        obj_history.append(objective)

        if np.linalg.norm(prev - x, 'fro') < tol:
            if lambda_val == regularization_param:
                break
            tol = tol / 100
            lambda_val = lambda_val / 10

    row_norms = np.sqrt(np.sum(x**2, axis=1))
    final_obj = 0.5 * np.linalg.norm(A @ x - b, 'fro')**2 + regularization_param * np.sum(row_norms)

    if return_history:
        return x, iteration, final_obj, obj_history 
    return x, iteration, final_obj


if __name__ == "__main__":
    A, b, u = generate_data()
    regularization_param = 1e-2
    x_init = np.random.randn(*u.shape)
    
    start_time = time.time()
    x_sol, iter_count, final_obj, obj_history = solve_group_lasso_alm_dual(x_init, A, b, regularization_param, return_history=True)
    elapsed_time = time.time() - start_time
    
    sparsity = compute_sparsity_ratio(x_sol)
    rel_error = compute_relative_error(x_sol, u)
    
    print(f'ALM-Dual: time={elapsed_time:.2f}s, iter={iter_count}, obj={final_obj:.5E}, sparsity={sparsity:.3f}, error={rel_error:.2E}')
