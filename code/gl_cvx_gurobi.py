"""
Group Lasso solver using CVXPY with Gurobi backend.
"""

import time
import numpy as np
import cvxpy as cp
from utils import generate_data, compute_relative_error, compute_sparsity_ratio


def solve_group_lasso_cvxpy_gurobi(x_init, A, b, regularization_param, solver_opts=None):
    num_vars, num_outputs = x_init.shape
    x = cp.Variable((num_vars, num_outputs))
    
    data_fidelity = 0.5 * cp.norm(A @ x - b, 'fro')**2
    group_penalty = regularization_param * cp.sum(cp.norm(x, axis=1))
    objective = data_fidelity + group_penalty
    
    problem = cp.Problem(cp.Minimize(objective))
    options = solver_opts if solver_opts is not None else {}
    problem.solve(solver=cp.GUROBI, **options)
    
    x_solution = x.value
    objective_value = problem.value
    num_iterations = problem.solver_stats.num_iters if problem.solver_stats else -1
    
    return x_solution, num_iterations, objective_value


if __name__ == "__main__":
    A, b, u = generate_data()
    regularization_param = 1e-2
    x_init = np.random.randn(*u.shape)
    
    start_time = time.time()
    x_sol, num_iters, obj_val = solve_group_lasso_cvxpy_gurobi(
        x_init, A, b, regularization_param
    )
    elapsed_time = time.time() - start_time
    
    sparsity = compute_sparsity_ratio(x_sol)
    rel_error = compute_relative_error(x_sol, u)
    
    print(f'CVXPY-Gurobi: time={elapsed_time:.2f}s, iter={num_iters}, '
          f'obj={obj_val:.5E}, sparsity={sparsity:.3f}, error={rel_error:.2E}')