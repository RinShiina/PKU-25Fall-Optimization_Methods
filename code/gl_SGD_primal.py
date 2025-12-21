"""
Subgradient method for Group Lasso with continuation strategy.
"""

import time
import numpy as np
from utils import generate_data, compute_relative_error, compute_sparsity_ratio


def solve_group_lasso_subgradient(x_init, A, b, regularization_param, max_iter=1000000, return_history=False):
    tol = 0.1
    lambda_current = regularization_param * 10000
    L = np.linalg.norm(A, 2)**2
    step_size_init = 1.0 / L
    step_size = step_size_init
    
    x = x_init.copy()
    obj_history = []
    
    def compute_objective(x_curr):
        row_norms = np.sqrt(np.sum(x_curr**2, axis=1))
        return 0.5 * np.linalg.norm(A @ x_curr - b, 'fro')**2 + regularization_param * np.sum(row_norms)
    
    obj_history.append(compute_objective(x))
    
    for iteration in range(1, max_iter + 1):
        x_prev = x.copy()
        
        # Compute subgradient
        row_norms = np.sqrt(np.sum(x**2, axis=1, keepdims=True))
        subgrad_reg = x / (row_norms + 1e-16)
        subgrad_reg[row_norms[:, 0] < 1e-16] = 0
        subgrad = A.T @ (A @ x - b) + lambda_current * subgrad_reg
        
        # Update with diminishing step size
        step_size *= 0.995
        x = x - step_size * subgrad
        
        obj_history.append(compute_objective(x))
        
        # Continuation strategy
        if np.linalg.norm(x - x_prev, 'fro') < tol:
            if lambda_current == regularization_param:
                break
            lambda_current /= 10
            tol /= 100
            step_size = step_size_init
    
    final_obj = obj_history[-1]
    
    if return_history:
        return x, iteration, final_obj, obj_history
    return x, iteration, final_obj


if __name__ == "__main__":
    A, b, u = generate_data()
    regularization_param = 1e-2
    x_init = np.random.randn(*u.shape)
    
    start_time = time.time()
    x_sol, num_iters, obj_val, obj_history = solve_group_lasso_subgradient(
        x_init, A, b, regularization_param, return_history=True
    )
    elapsed_time = time.time() - start_time
    
    sparsity = compute_sparsity_ratio(x_sol)
    rel_error = compute_relative_error(x_sol, u)
    
    print(f'Subgradient: time={elapsed_time:.2f}s, iter={num_iters}, '
          f'obj={obj_val:.5E}, sparsity={sparsity:.3f}, error={rel_error:.2E}')