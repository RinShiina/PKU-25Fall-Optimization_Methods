"""
Group Lasso solver using CVXPY with MOSEK and SOCP formulation.
"""

import time
import numpy as np
import cvxpy as cp
from utils import generate_data, compute_relative_error, compute_sparsity_ratio


def solve_group_lasso_mosek(x_init, A, b, regularization_param, solver_opts=None):
    num_vars, num_outputs = x_init.shape
    num_measurements, _ = A.shape
    
    x = cp.Variable((num_vars, num_outputs))
    y = cp.Variable((num_measurements, num_outputs))
    s = cp.Variable(num_vars, nonneg=True)
    t = cp.Variable(nonneg=True)
    lambda_param = 1
    
    objective = cp.Minimize(t + regularization_param * cp.sum(s))
    
    constraints = []
    for j in range(num_outputs):
        constraints.append(A @ x[:, j] - y[:, j] == b[:, j])
    
    constraints.append(cp.SOC(t, cp.vec(y)))
    
    for i in range(num_vars):
        constraints.append(cp.SOC(s[i], x[i, :]))
    
    problem = cp.Problem(objective, constraints)
    solver = cp.MOSEK if solver_opts is None else solver_opts.get("solver", cp.MOSEK)
    problem.solve(solver=solver)
    
    x_solution = x.value
    objective_value = problem.value
    num_iterations = problem.solver_stats.num_iters if problem.solver_stats else -1
    
    return x_solution, num_iterations, objective_value


if __name__ == "__main__":
    A, b, u = generate_data()
    regularization_param = 1e-2
    x_init = np.random.randn(*u.shape)
    
    start_time = time.time()
    x_sol, num_iters, obj_val = solve_group_lasso_mosek(x_init, A, b, regularization_param)
    elapsed_time = time.time() - start_time
    
    sparsity = compute_sparsity_ratio(x_sol)
    rel_error = compute_relative_error(x_sol, u)
    
    print(f'MOSEK-SOCP: time={elapsed_time:.2f}s, iter={num_iters}, '
          f'obj={obj_val:.5E}, sparsity={sparsity:.3f}, error={rel_error:.2E}')