"""
Block Coordinate Descent for primal formulation of Group Lasso.
"""

import time
import numpy as np
from utils import generate_data, compute_relative_error, compute_sparsity_ratio


def solve_group_lasso_bcd_primal(x_init, A, b, regularization_param, return_history=False):
    tol = 1e-5
    
    n, l = x_init.shape
    m = A.shape[0]
    
    A_sq_norms = np.sum(A**2, axis=0)
    
    x = x_init.copy()
    R = A @ x - b
    
    gradient_init = A.T @ R
    grad_norms = np.sqrt(np.sum(gradient_init**2, axis=1))
    lambda_max_val = np.max(grad_norms)
    
    lambda_current = max(lambda_max_val, regularization_param * 100)
    lambda_target = regularization_param
    lambda_decay = 0.6
    
    obj_history = []
    
    def compute_objective(x_curr, R_curr):
        row_norms = np.sqrt(np.sum(x_curr**2, axis=1))
        return 0.5 * np.linalg.norm(R_curr, 'fro')**2 + regularization_param * np.sum(row_norms)
    
    obj_history.append(compute_objective(x, R))
    
    total_iters = 0
    max_stage_iters = 50
    
    while True:
        for iter_stage in range(max_stage_iters):
            max_change = 0.0
            
            permutation = np.random.permutation(n)
            
            for i in permutation:
                L_i = A_sq_norms[i]
                if L_i < 1e-12:
                    continue
                
                x_i_old = x[i, :].copy()
                A_i = A[:, i]
                
                grad_i = A_i @ R
                v = x_i_old - grad_i / L_i
                
                threshold = lambda_current / L_i
                v_norm = np.linalg.norm(v)
                
                if v_norm <= threshold:
                    x_i_new = np.zeros_like(v)
                else:
                    x_i_new = v * (1 - threshold / v_norm)
                
                diff = x_i_new - x_i_old
                diff_norm = np.linalg.norm(diff)
                
                if diff_norm > 1e-12:
                    x[i, :] = x_i_new
                    R += np.outer(A_i, diff)
                    max_change = max(max_change, diff_norm)
            
            total_iters += 1
            if max_change < tol * 10:
                break
        
        R = A @ x - b
        obj_history.append(compute_objective(x, R))
        
        if lambda_current <= lambda_target:
            break
            
        lambda_current = max(lambda_target, lambda_current * lambda_decay)
        tol = max(1e-6, tol * 0.8)

    for _ in range(100):
        max_change = 0.0
        for i in range(n):
            L_i = A_sq_norms[i]
            x_i_old = x[i, :].copy()
            A_i = A[:, i]
            grad_i = A_i @ R
            v = x_i_old - grad_i / L_i
            
            threshold = regularization_param / L_i
            v_norm = np.linalg.norm(v)
            if v_norm <= threshold:
                x_i_new = np.zeros_like(v)
            else:
                x_i_new = v * (1 - threshold / v_norm)
            
            diff = x_i_new - x_i_old
            if np.linalg.norm(diff) > 1e-12:
                x[i, :] = x_i_new
                R += np.outer(A_i, diff)
                max_change = max(max_change, np.linalg.norm(diff))
        
        obj_history.append(compute_objective(x, R))
        if max_change < 1e-6:
            break
        total_iters += 1

    final_obj = obj_history[-1]

    if return_history:
        return x, total_iters, final_obj, obj_history
    return x, total_iters, final_obj


if __name__ == "__main__":
    A, b, u = generate_data()
    regularization_param = 1e-2
    x_init = np.random.randn(*u.shape)
    
    start_time = time.time()
    x_sol, iter_count, final_obj, obj_history = solve_group_lasso_bcd_primal(
        x_init, A, b, regularization_param, return_history=True
    )
    elapsed_time = time.time() - start_time
    
    sparsity = compute_sparsity_ratio(x_sol)
    rel_error = compute_relative_error(x_sol, u)
    
    print(f'BCD-Primal: time={elapsed_time:.2f}s, iter={iter_count}, '
          f'obj={final_obj:.5E}, sparsity={sparsity:.3f}, error={rel_error:.2E}')
