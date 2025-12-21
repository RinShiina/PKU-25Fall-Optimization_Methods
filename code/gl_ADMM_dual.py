"""
ADMM for dual formulation of Group Lasso.
"""

import time
import numpy as np
from utils import generate_data, compute_relative_error, compute_sparsity_ratio


def solve_group_lasso_admm_dual(x_init, A, b, regularization_param, return_history=False):
    tol = 1e-1
    max_iter = 30000
    lambda_val = regularization_param * 1e3
    tau = 1
    rho_init = 1e-2
    rho = rho_init
    
    m, l = b.shape
    z = np.zeros((m, l))
    x = x_init.copy()

    AAt = A @ A.T
    I = np.eye(m)
    M = I + rho * AAt

    obj_history = []

    for iteration in range(max_iter):
        prev = x.copy()

        w = x / rho + A.T @ z
        t = np.sqrt(np.sum(w**2, axis=1))
        idx = (t > lambda_val)
        if np.any(idx):
            w[idx, :] = lambda_val * w[idx, :] / t[idx][:, None]

        x = x + tau * rho * (A.T @ z - w)

        rhs = b + A @ (rho * w - x)
        z = np.linalg.solve(M, rhs)

        row_norms = np.sqrt(np.sum(x**2, axis=1))
        objective = 0.5 * np.linalg.norm(A @ x - b, 'fro')**2 + regularization_param * np.sum(row_norms)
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
    x_sol, iter_count, final_obj, obj_history = solve_group_lasso_admm_dual(x_init, A, b, regularization_param, return_history=True)
    elapsed_time = time.time() - start_time
    
    sparsity = compute_sparsity_ratio(x_sol)
    rel_error = compute_relative_error(x_sol, u)
    
    print(f'ADMM-Dual: time={elapsed_time:.2f}s, iter={iter_count}, obj={final_obj:.5E}, sparsity={sparsity:.3f}, error={rel_error:.2E}')
