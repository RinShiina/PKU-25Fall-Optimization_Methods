"""
Proximal Point Algorithm for dual formulation of Group Lasso.
"""

import time
import numpy as np
from utils import generate_data, compute_relative_error, compute_sparsity_ratio


def solve_group_lasso_ppa_dual(x_init, A, b, regularization_param, return_history=False):
    max_outer = 100
    tol_outer = 1e-5
    
    rho = 1.0
    rho_increase = 2.0
    rho_max = 1e6
    
    n, l = x_init.shape
    m = A.shape[0]
    
    x = np.zeros((n, l))
    y = np.zeros((m, l)) 
    
    AtA_norm = np.linalg.norm(A, 2)**2
    step_size = 1.0 / AtA_norm
    
    obj_history = []
    
    def compute_objective(x_curr):
        row_norms = np.sqrt(np.sum(x_curr**2, axis=1))
        return 0.5 * np.linalg.norm(A @ x_curr - b, 'fro')**2 + regularization_param * np.sum(row_norms)
    
    obj_history.append(compute_objective(x))
    
    total_inner_iters = 0
    
    for outer_iter in range(max_outer):
        x_prev_outer = x.copy()
        
        target = b - y / rho
        effective_mu = regularization_param * (1.0 + 1.0 / rho)
        
        z = x.copy()
        t = 1.0
        
        max_inner = 50 if rho < 100 else 100
        
        for inner_iter in range(max_inner):
            x_old_inner = x.copy()
            
            residual = A @ z - target
            grad = A.T @ residual
            x_temp = z - step_size * grad
            
            threshold = effective_mu * step_size
            
            row_norms = np.sqrt(np.sum(x_temp**2, axis=1))
            denom = np.maximum(row_norms, 1e-16)
            scaling = np.maximum(1 - threshold / denom, 0)
            x = x_temp * scaling[:, None]
            
            t_new = (1 + np.sqrt(1 + 4 * t**2)) / 2
            z = x + ((t - 1) / t_new) * (x - x_old_inner)
            t = t_new
            
            if np.linalg.norm(x - x_old_inner, 'fro') < 1e-6:
                break
        
        total_inner_iters += (inner_iter + 1)
        
        primal_res = A @ x - b
        y = (y + rho * primal_res) / (1.0 + rho)
        
        curr_obj = compute_objective(x)
        obj_history.append(curr_obj)
        
        norm_diff = np.linalg.norm(x - x_prev_outer, 'fro')
        
        if norm_diff < tol_outer:
            break
            
        rho = min(rho * rho_increase, rho_max)
    
    final_obj = obj_history[-1]
    
    if return_history:
        return x, total_inner_iters, final_obj, obj_history
    return x, total_inner_iters, final_obj


if __name__ == "__main__":
    A, b, u = generate_data()
    regularization_param = 1e-2
    x_init = np.zeros_like(u)
    
    start_time = time.time()
    x_sol, iter_count, final_obj, obj_history = solve_group_lasso_ppa_dual(
        x_init, A, b, regularization_param, return_history=True
    )
    elapsed_time = time.time() - start_time
    
    sparsity = compute_sparsity_ratio(x_sol)
    rel_error = compute_relative_error(x_sol, u)
    
    print(f'PPA-Dual: time={elapsed_time:.2f}s, iter={iter_count}, '
          f'obj={final_obj:.5E}, sparsity={sparsity:.3f}, error={rel_error:.2E}')
