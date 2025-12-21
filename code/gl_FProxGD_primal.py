"""
Fast proximal gradient descent (FISTA) for Group Lasso.
"""

import time
import numpy as np
from utils import generate_data, compute_relative_error, compute_sparsity_ratio


def solve_group_lasso_fast_proximal_gradient(x_init, A, b, regularization_param, 
                                             max_iter=10000, return_history=False):
    tol = 1e-1
    lambda_current = regularization_param * 1e3
    
    AtA = A.T @ A
    Atb = A.T @ b
    L = np.linalg.norm(A, 2)**2
    step_size = 1.0 / L
    
    x = x_init.copy()
    v = np.zeros_like(x_init)
    obj_history = []
    
    def compute_objective(x_curr):
        row_norms = np.sqrt(np.sum(x_curr**2, axis=1))
        return 0.5 * np.linalg.norm(A @ x_curr - b, 'fro')**2 + regularization_param * np.sum(row_norms)
    
    for iteration in range(1, max_iter + 1):
        x_prev = x.copy()
        
        # FISTA momentum step
        y = x + (iteration / (iteration + 3)) * v
        
        # Gradient step on smooth part
        gradient_y = AtA @ y - Atb
        y = y - step_size * gradient_y
        
        # Proximal operator for group L2 norm
        row_norms = np.sqrt(np.sum(y**2, axis=1))
        scaling = np.maximum(1 - (step_size * lambda_current) / (row_norms + 1e-16), 0)
        x = scaling[:, np.newaxis] * y
        
        # Update momentum
        v = x - x_prev
        
        obj_history.append(compute_objective(x))
        
        # Continuation strategy
        if np.linalg.norm(v, 'fro') < tol:
            if lambda_current == regularization_param:
                break
            lambda_current /= 10
            tol /= 100
    
    final_obj = obj_history[-1]
    
    if return_history:
        return x, iteration, final_obj, obj_history
    return x, iteration, final_obj


if __name__ == "__main__":
    A, b, u = generate_data()
    regularization_param = 1e-2
    x_init = np.random.randn(*u.shape)
    
    start_time = time.time()
    x_sol, num_iters, final_obj, obj_history = solve_group_lasso_fast_proximal_gradient(
        x_init, A, b, regularization_param, return_history=True
    )
    elapsed_time = time.time() - start_time
    
    sparsity = compute_sparsity_ratio(x_sol)
    rel_error = compute_relative_error(x_sol, u)
    
    print(f'Fast-Proximal-Gradient (FISTA): time={elapsed_time:.2f}s, iter={num_iters}, '
          f'obj={final_obj:.5E}, sparsity={sparsity:.3f}, error={rel_error:.2E}')
