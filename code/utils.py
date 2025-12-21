"""
Utility functions for Group Lasso optimization experiments.
"""

import os
import numpy as np
import matplotlib.pyplot as plt


ASSETS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'assets')
os.makedirs(ASSETS_DIR, exist_ok=True)


def generate_data(seed=97006855):
    np.random.seed(seed)
    n = 512
    m = 256
    l = 2
    
    A = np.random.randn(m, n)
    k = round(n * 0.1)
    p = np.random.permutation(n)[:k]
    u = np.zeros((n, l))
    u[p, :] = np.random.randn(k, l)
    b = A @ u
    
    return A, b, u


def compute_relative_error(x_approx, x_true):
    numerator = np.linalg.norm(x_approx - x_true, 'fro')
    denominator = np.linalg.norm(x_true, 'fro') + 1e-12
    return numerator / denominator


def compute_sparsity_ratio(x_mat, threshold_ratio=1e-6):
    abs_max = np.max(np.abs(x_mat))
    threshold = threshold_ratio * abs_max
    num_nonzero = np.sum(np.abs(x_mat) > threshold)
    total_elements = np.prod(x_mat.shape)
    return num_nonzero / total_elements


def visualize_convergence_stages(objective_history, method_name='', figsize=(12, 9)):
    num_iters = len(objective_history)
    
    if num_iters >= 3:
        split_idx1 = num_iters // 3
        split_idx2 = (2 * num_iters) // 3
    else:
        split_idx1 = num_iters // 2
        split_idx2 = num_iters
    
    fig, axes = plt.subplots(3, 1, figsize=figsize)
    stage_names = ['Initial Phase', 'Intermediate Phase', 'Final Phase']
    stage_data = [(0, split_idx1), (split_idx1, split_idx2), (split_idx2, num_iters)]
    
    for ax, stage_name, (start, end) in zip(axes, stage_names, stage_data):
        if start < end:
            iterations = range(start, end)
            values = objective_history[start:end]
            ax.plot(iterations, values, color='darkgreen', linewidth=1.5, alpha=0.8)
            ax.set_title(f'{stage_name} - Objective Function', fontsize=12, fontweight='bold')
            ax.set_xlabel('Iteration Index', fontsize=10)
            ax.set_ylabel('Objective Value', fontsize=10)
            ax.grid(True, alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, f'{method_name}_convergence_stages.png'), dpi=150, bbox_inches='tight')
    plt.show()


def visualize_solution_comparison(x_computed, x_ground_truth, method_label, figsize=(18, 8)):
    num_rows, num_cols = x_computed.shape
    
    fig, axes = plt.subplots(num_cols, 1, figsize=figsize)
    if num_cols == 1:
        axes = [axes]
    
    index_range = np.arange(1, num_rows + 1)
    
    for col_idx, ax in enumerate(axes):
        ax.scatter(index_range, x_ground_truth[:, col_idx], 
                  marker='x', s=60, color='#1f77b4', 
                  label='Ground Truth', alpha=0.7, linewidths=2)
        
        ax.scatter(index_range, x_computed[:, col_idx], 
                  marker='o', s=80, facecolors='none', 
                  edgecolors='#d62728', linewidths=2,
                  label=f'{method_label} Solution', alpha=0.8)
        
        ax.set_xlim([1, num_rows])
        ax.set_title(f'Solution Component $x_{{{col_idx+1}}}$ - {method_label}', 
                    fontsize=13, fontweight='bold')
        ax.set_xlabel('Variable Index', fontsize=11)
        ax.set_ylabel('Coefficient Value', fontsize=11)
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3, linestyle=':')
    
    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, f'{method_label}_solution_comparison.png'), dpi=150, bbox_inches='tight')
    plt.show()


def visualize_convergence_rate(objective_vals, optimal_val, method_name='', figsize=(9, 6)):
    objective_array = np.array(objective_vals)
    relative_gaps = (objective_array - optimal_val) / optimal_val
    relative_gaps = np.maximum(relative_gaps, 1e-16)
    
    fig, ax = plt.subplots(figsize=figsize)
    
    iter_indices = np.arange(len(relative_gaps))
    ax.semilogy(iter_indices, relative_gaps, 
               marker='s', markersize=4, linestyle='-', 
               color='#ff7f0e', linewidth=1.5, alpha=0.7,
               markerfacecolor='#ff7f0e', markeredgewidth=0)

    ax.set_title(f'Convergence Analysis - {method_name}', fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel('Iteration Number', fontsize=11)
    ax.set_ylabel('Relative Objective Gap', fontsize=11)
    ax.grid(True, which='both', alpha=0.4, linestyle='--', linewidth=0.5)
    
    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, f'{method_name}_convergence_rate.png'), dpi=150, bbox_inches='tight')
    plt.show()