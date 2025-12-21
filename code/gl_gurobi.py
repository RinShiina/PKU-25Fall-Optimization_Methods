"""
Group Lasso solver using native Gurobi API with SOCP formulation.
"""

import time
import numpy as np
import gurobipy as gp
from gurobipy import GRB
from utils import generate_data, compute_relative_error, compute_sparsity_ratio


def solve_group_lasso_gurobi(x_init, A, b, regularization_param, lambda_param=1):
    num_vars, num_outputs = x_init.shape
    num_measurements = A.shape[0]
    
    model = gp.Model("group_lasso_socp")
    model.setParam('OutputFlag', 0)
    
    x_vars = model.addVars(num_vars, num_outputs, lb=-GRB.INFINITY, name="x")
    y_vars = model.addVars(num_measurements, num_outputs, lb=-GRB.INFINITY, name="y")
    s_vars = model.addVars(num_vars, lb=0, name="s")
    t_var = model.addVar(lb=0, name="t")
    
    model.setObjective(t_var + regularization_param * gp.quicksum(s_vars[i] for i in range(num_vars)), 
                       GRB.MINIMIZE)
    
    for j in range(num_outputs):
        for i in range(num_measurements):
            model.addConstr(
                gp.quicksum(A[i, k] * x_vars[k, j] for k in range(num_vars)) - y_vars[i, j] == b[i, j]
            )
    
    lhs_y = gp.quicksum(y_vars[i, j] * y_vars[i, j] 
                        for i in range(num_measurements) for j in range(num_outputs))
    model.addQConstr(lhs_y <= lambda_param * t_var, name="soc_y")
    
    for i in range(num_vars):
        lhs_xi = gp.quicksum(x_vars[i, j] * x_vars[i, j] for j in range(num_outputs))
        model.addQConstr(lhs_xi <= s_vars[i] * s_vars[i], name=f"soc_x_{i}")
    
    model.optimize()
    
    x_solution = np.array([[x_vars[i, j].X for j in range(num_outputs)] for i in range(num_vars)])
    objective_value = model.ObjVal
    num_iterations = model.BarIterCount
    
    return x_solution, num_iterations, objective_value


if __name__ == "__main__":
    A, b, u = generate_data()
    regularization_param = 1e-2
    x_init = np.random.randn(*u.shape)
    
    start_time = time.time()
    x_sol, num_iters, obj_val = solve_group_lasso_gurobi(x_init, A, b, regularization_param)
    elapsed_time = time.time() - start_time
    
    sparsity = compute_sparsity_ratio(x_sol)
    rel_error = compute_relative_error(x_sol, u)
    
    print(f'Gurobi-Native: time={elapsed_time:.2f}s, iter={num_iters}, '
          f'obj={obj_val:.5E}, sparsity={sparsity:.3f}, error={rel_error:.2E}')