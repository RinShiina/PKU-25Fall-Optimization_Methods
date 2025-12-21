"""
Gradient descent for Group Lasso with epsilon-smoothing and continuation.
"""

import time
import numpy as np
from utils import generate_data, compute_relative_error, compute_sparsity_ratio


def solve_group_lasso_gradient_descent(x_init, A, b, regularization_param, 
                                       epsilon=1e-10, max_iter=100000, return_history=False):
    tol = 0.1
    L = np.linalg.norm(A, 2)**2
    step_size_init = 1.0 / L
    step_size = step_size_init
    lambda_current = regularization_param * 1000
    
    x = x_init.copy()
    obj_history = []
    
    # Continuation parameters for epsilon
    epsilon_current = epsilon * 1e3
    epsilon_min = epsilon
    epsilon_decay = 10
    tol_decay = 100
    
    def compute_objective(x_curr, eps):
        row_norms_sq = np.sum(x_curr**2, axis=1)
        return 0.5 * np.linalg.norm(A @ x_curr - b, 'fro')**2 + regularization_param * np.sum(np.sqrt(row_norms_sq + eps))
    
    obj_history.append(compute_objective(x, epsilon_current))
    
    # Epsilon continuation loop
    while epsilon_current > epsilon_min:
        for _ in range(max_iter):
            x_prev = x.copy()
            
            # Compute smoothed gradient
            row_norms_sq = np.sum(x**2, axis=1, keepdims=True)
            denom = np.sqrt(row_norms_sq + epsilon_current)
            smooth_grad_reg = x / (denom + 1e-16)
            smooth_grad_reg[row_norms_sq[:, 0] < 1e-14] = 0
            
            gradient = A.T @ (A @ x - b) + lambda_current * smooth_grad_reg
            
            # Standard gradient descent update
            step_size *= 0.9999
            x = x - step_size * gradient
            
            obj_history.append(compute_objective(x, epsilon_current))
            
            if np.linalg.norm(x - x_prev, 'fro') < tol:
                if lambda_current == regularization_param:
                    break
                lambda_current /= 10
                break
        
        epsilon_current /= epsilon_decay
        tol /= tol_decay
        step_size = step_size_init
    
    # Final refinement with target epsilon
    for _ in range(max_iter):
        x_prev = x.copy()
        
        row_norms_sq = np.sum(x**2, axis=1, keepdims=True)
        denom = np.sqrt(row_norms_sq + epsilon)
        smooth_grad_reg = x / (denom + 1e-16)
        
        gradient = A.T @ (A @ x - b) + regularization_param * smooth_grad_reg
        
        step_size *= 0.9999
        x = x - step_size * gradient
        
        obj_history.append(compute_objective(x, epsilon))
        
        if np.linalg.norm(x - x_prev, 'fro') < tol / tol_decay:
            break
    
    final_obj = obj_history[-1]
    
    if return_history:
        return x, len(obj_history), final_obj, obj_history
    return x, len(obj_history), final_obj


if __name__ == "__main__":
    A, b, u = generate_data()
    regularization_param = 1e-2
    x_init = np.random.randn(*u.shape)
    
    start_time = time.time()
    x_sol, num_iters, final_obj, obj_history = solve_group_lasso_gradient_descent(
        x_init, A, b, regularization_param, return_history=True
    )
    elapsed_time = time.time() - start_time
    
    sparsity = compute_sparsity_ratio(x_sol)
    rel_error = compute_relative_error(x_sol, u)
    
    print(f'Gradient-Descent: time={elapsed_time:.2f}s, iter={num_iters}, '
          f'obj={final_obj:.5E}, sparsity={sparsity:.3f}, error={rel_error:.2E}')
