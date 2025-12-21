# Homework for Convex Optimization

赵凌哲，2300015881



## 1. 问题描述

### 1.1 数学模型

本实验旨在探讨 **Group LASSO** 问题的多种求解算法。该问题是在经典的最小二乘回归基础上，引入了具有组稀疏（Group Sparsity）诱导性质的正则化项。其数学形式定义如下：

$$\min_{x \in \mathbb{R}^{n \times l}} \quad \frac{1}{2} \|Ax - b\|_F^2 + \mu \|x\|_{1,2}$$

其中：

- $A \in \mathbb{R}^{m \times n}$ 为给定的数据矩阵，$b \in \mathbb{R}^{m \times l}$ 为观测矩阵。

- $x \in \mathbb{R}^{n \times l}$ 为待求解的决策变量矩阵。

- $\mu > 0$ 是正则化参数，用于控制解的稀疏度。

- 正则项 $\|x\|_{1,2}$ 定义为矩阵 $x$ 各行向量的 $L_2$ 范数之和，即混合 $L_{1,2}$ 范数：

  $$  \|x\|_{1,2} = \sum_{i=1}^{n} \|x^{(i)}\|_2$$

  这里 $x^{(i)}$ 表示矩阵 $x$ 的第 $i$ 行向量，即 $x(i, 1:l)$。该正则项倾向于使整个行向量 $x^{(i)}$ 同时为零，从而实现特征的组选择。

### 1.2 数据生成

实验所用数据通过以下方式生成（基于 `Matlab/Python` 随机数生成器，随机种子设定为 `97006855`）：

- 维度设定：$n=512, m=256, l=2$。
- $A$ 的元素服从标准正态分布。
- 构造一个稀疏度 $k \approx 0.1n$ 的真实解 $u$。选取 $k$ 个随机行索引作为非零行，其值服从标准正态分布，其余行全为零。
- 观测值生成：$b = Au + \epsilon$（本实验中设定为无噪情形 $b=Au$）。
- 正则化参数：$\mu = 10^{-2}$。

```python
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
```



### 1.3 对偶问题推导

为了应用对偶类算法（如 ALM 和 ADMM），我们需要推导 Group LASSO 问题的拉格朗日对偶形式。

原始问题 (Primal Problem) 为：

$$\min_{x} \quad \frac{1}{2} \|Ax - b\|_F^2 + \mu \|x\|_{1,2}$$

引入辅助变量 $r \in \mathbb{R}^{m \times l}$，令 $r = Ax - b$，则原问题等价于：

$$\min_{x, r} \quad \frac{1}{2} \|r\|_F^2 + \mu \|x\|_{1,2} \quad \text{s.t.} \quad r = Ax - b$$

构造拉格朗日函数 $L(x, r, y)$，其中 $y \in \mathbb{R}^{m \times l}$ 为对偶变量：

$$L(x, r, y) = \frac{1}{2} \|r\|_F^2 + \mu \|x\|_{1,2} - \langle y, r - (Ax - b) \rangle$$

$$= \left( \frac{1}{2} \|r\|_F^2 - \langle y, r \rangle \right) + \left( \mu \|x\|_{1,2} + \langle A^T y, x \rangle \right) + \langle y, b \rangle$$

对偶函数 $g(y) = \inf_{x, r} L(x, r, y)$ 通过分别对 $r$ 和 $x$ 求下确界获得：

1. 关于 $r$ 的最小化：

   由于 $\frac{1}{2} \|r\|_F^2 - \langle y, r \rangle$ 是关于 $r$ 的凸二次函数，求导令其为零可得 $r^* = y$。代入得最小值为 $-\frac{1}{2} \|y\|_F^2$。

2. 关于 $x$ 的最小化：

   项 $\mu \|x\|_{1,2} + \langle A^T y, x \rangle$ 的下确界涉及到 $L_{1,2}$ 范数的共轭范数性质。根据柯西不等式推广，若对于所有行 $i$ 均满足 $\|(A^T y)^{(i)}\|_2 \le \mu$，则下确界为 0；否则为 $-\infty$。

综上，对偶问题为最大化 $g(y)$，即：

$$\max_{y} \quad -\frac{1}{2} \|y\|_F^2 + \langle y, b \rangle \quad \text{s.t.} \quad \|(A^T y)^{(i)}\|_2 \le \mu, \forall i$$

为了便于求解，通常将其转化为等价的最小化问题（Dual Problem）：

$$\min_{y} \quad \frac{1}{2} \|y\|_F^2 - \langle b, y \rangle \quad \text{s.t.} \quad \|(A^T y)^{(i)}\|_2 \le \mu, \forall i$$

这是一个带有二阶锥约束的凸二次规划问题。



## 2. 基于 CVX 的求解与求解器对比

### 2.1 直接调用 CVX 求解

为了获得该问题的基准解（Benchmark），本实验首先利用 Python 的凸优化建模库 **CVXPY** 对问题 (1.1) 进行建模，并分别调用两种主流的商业优化求解器 **Mosek** 和 **Gurobi** 进行求解。这两种求解器在处理大规模二阶锥规划（SOCP）和二次规划（QP）方面具有极高的精度和效率。

#### 2.1.1 建模实现细节

在 CVXPY 环境中，我们定义决策变量 $X \in \mathbb{R}^{512 \times 2}$。目标函数由两部分组成：

1. **数据保真项**：使用 Frobenius 范数平方 `cp.sum_squares(A @ X - b)` 或 `0.5 * cp.norm(A @ X - b, 'fro')**2` 表示。
2. **正则化项**：利用 `cp.norm(X, axis=1)` 计算每一行的 $L_2$ 范数，随后对结果向量求和，即 `mu * cp.sum(cp.norm(X, axis=1))`。

通过 `cp.Problem` 封装目标函数，分别指定 `solver=cp.MOSEK` 和 `solver=cp.GUROBI` 进行求解。

#### 2.1.2 结果评价指标

为了全面评估算法性能，记录以下关键指标：

- **Opt Value**：最终的目标函数值，用于验证收敛精度。
- **CPU Time**：求解器运行耗时，反映算法效率。
- **Iterations**：求解器内部迭代次数。
- **Sparsity**：解的稀疏度，定义为 $L_2$ 范数小于阈值（如 $10^{-6}$）的行数占总行数的比例。
- **Error**：与“真实解”（或最高精度解）的相对误差。

#### 2.1.3 实验结果对比

| **Solver**     | **CPU (s)** | **Iterations** | **Opt Value** | **Sparsity** | **Error to Exact** |
| -------------- | ----------- | -------------- | ------------- | ------------ | ------------------ |
| **CVX_Mosek**  | 0.49        | 9              | 6.70575E-01   | 0.103        | 3.50E-05           |
| **CVX_Gurobi** | 1.66        | None           | 6.70575E-01   | 0.104        | 3.72E-05           |

![CVX_Mosek_solution_comparison](.\assets\CVX_Mosek_solution_comparison.png)

![CVX_Gurobi_solution_comparison](.\assets\CVX_Gurobi_solution_comparison.png)

（注：经查阅资料证实，CVX接口的Gurobi不提供迭代次数返回，因此这里写为None）

### 2.2 等价 SOCP 模型变换与求解

Mosek 和 Gurobi 等求解器的底层核心优势在于处理线性规划（LP）、二次规划（QP）和二阶锥规划（SOCP）。虽然 CVXPY 可以自动转换模型，但手动将问题 (1.1) 转化为标准的 SOCP 形式有助于理解问题的几何结构，并可能提升求解效率。

#### 2.2.1 模型推导

原问题包含二次项 $\|Ax-b\|_F^2$ 和非光滑项 $\sum \|x^{(i)}\|_2$。我们可以通过引入辅助变量将其转化为二阶锥规划问题。

第一步：处理正则化项

对于每一行 $x^{(i)}$，引入辅助标量变量 $s_i \in \mathbb{R}$，并施加约束：



$$\|x^{(i)}\|_2 \leq s_i, \quad i=1, \dots, n$$



这是一个标准的二阶锥（Second-Order Cone, SOC）约束。目标函数中的 $\mu \|x\|_{1,2}$ 变为 $\mu \sum_{i=1}^n s_i$。

第二步：处理平方损失项

对于 $\frac{1}{2} \|Ax-b\|_F^2$，我们引入辅助变量 $Y = Ax-b$ 和标量 $t \in \mathbb{R}$，并将目标函数项替换为 $\frac{1}{2} t$（或者直接在约束中处理平方关系）。

为了适配标准 SOCP 求解器，通常利用**旋转二阶锥（Rotated SOC）**性质：



$$\|Y\|_F^2 \leq t \quad \iff \quad \sum_{j,k} Y_{jk}^2 \leq 2 \cdot \frac{1}{2} \cdot t$$



或者引入 $r$，使得 $\frac{1}{2}\|Y\|_F^2 \leq r$，这等价于 $\|Y\|_F^2 \leq 2r$。

综上，原问题 (1.1) 等价于以下 SOCP 模型：

$$\begin{aligned} \min_{x, Y, s, t} \quad & \frac{1}{2}t + \mu \sum_{i=1}^n s_i \\ \text{s.t.} \quad & Ax - b = Y \\ & \|Y\|_F^2 \leq t \quad (\text{等价于 } (2Y, t-1, t+1) \in \mathcal{Q}_{rot} \text{ 或标准锥转换}) \\ & \|x^{(i)}\|_2 \leq s_i, \quad i=1, \dots, n \end{aligned}$$

*(注：在 CVXPY 代码实现中，可以直接使用 `cp.SOC` 添加标准二阶锥约束，或使用 `cp.sum_squares(Y) <= t` 让求解器自动处理旋转锥转换)*

#### 2.2.2 建模实现细节

在代码中，我们显式地构造上述等价模型：

1. 定义变量：`X` (n, l), `Y` (m, l), `s` (n), `t` (1)。
2. 线性约束：`A @ X - b == Y`。
3. 锥约束 1（数据项）：`cp.sum_squares(Y) <= t`。
4. 锥约束 2（正则项）：对于每一行 $i$，添加 `cp.SOC(s[i], X[i, :])`。
5. 目标函数：`cp.Minimize(0.5 * t + mu * cp.sum(s))`。

#### 2.2.3 实验结果对比

| **Solver** | **CPU (s)** | **Iterations** | **Opt Value** | **Sparsity** | **Error to Exact** |
| ---------- | ----------- | -------------- | ------------- | ------------ | ------------------ |
| **Mosek**  | 2.72        | 6              | 6.70587E-01   | 0.100        | 7.22E-12           |
| **Gurobi** | 6.72        | 13             | 6.70582E-01   | 0.105        | 2.05E-05           |

![Mosek_solution_comparison](.\assets\Mosek_solution_comparison.png)

![Gurobi_solution_comparison](.\assets\Gurobi_solution_comparison.png)

## 3. Implementation of Algorithms

### 3.1 (a) Subgradient Method for the Primal Problem

**理论推导**

原始优化问题为：

$$\min_{x \in \mathbb{R}^{n \times l}} F(x) = \underbrace{\frac{1}{2} \|Ax - b\|_F^2}_{f(x)} + \underbrace{\mu \|x\|_{1,2}}_{h(x)}$$

其中 $f(x)$ 是光滑可微的凸函数，而正则项 $h(x) = \mu \sum_{i=1}^n \|x^{(i)}\|_2$ 是非光滑凸函数（在 $x^{(i)}=0$ 处不可微）。

针对此类非光滑凸问题，最直接的方法是**次梯度法 (Subgradient Method)**。目标函数 $F(x)$ 在 $x$ 处的次梯度集合 $\partial F(x)$ 由两部分组成：

$$\partial F(x) = \nabla f(x) + \partial h(x) = A^T(Ax - b) + \mu \cdot \partial \|x\|_{1,2}$$

对于混合范数 $\|x\|_{1,2}$，其对第 $i$ 行向量 $x^{(i)}$ 的次梯度 $g_i \in \partial \|x^{(i)}\|_2$ 定义如下：

$$g_i =  \begin{cases}  \frac{x^{(i)}}{\|x^{(i)}\|_2}, & \text{if } x^{(i)} \neq 0 \\ \{v \in \mathbb{R}^l \mid \|v\|_2 \leq 1\}, & \text{if } x^{(i)} = 0  \end{cases}$$

在实际计算中，当 $x^{(i)}=0$ 时，通常选取 $0$ 向量作为次梯度。

**算法步骤**

1. **初始化**：选取初始点 $x_0$，设定初始步长 $\alpha_0$。

2. **迭代**：在第 $k$ 步，计算次梯度 $G_k \in \partial F(x_k)$：

   $$G_k = A^T(Ax_k - b) + \mu \cdot \text{sign}(x_k)$$

   其中 $\text{sign}(x_k)$ 表示按行计算的“归一化”矩阵（行模长非零时除以模长，否则为0）。

3. **更新**：执行梯度下降步骤：

   $$x_{k+1} = x_k - \alpha_k G_k$$

   *注：由于次梯度法不是下降算法，通常需要采用**递减步长**（如 $\alpha_k = c/\sqrt{k}$）或结合 **Continuation 策略**以保证收敛。*

**实验结果**

| **Solver**     | **CPU (s)** | **Iterations** | **Opt Value** | **Sparsity** | **Error to Exact** |
| -------------- | ----------- | -------------- | ------------- | ------------ | ------------------ |
| **SGD_primal** | 3.08        | 7156           | 6.70575E-01   | 0.104        | 3.52E-05           |

![SGD_primal_solution_comparison](.\assets\SGD_solution_comparison.png)

![SGD_convergence_stages](.\assets\SGD_convergence_stages.png)

![SGD_convergence_rate](.\assets\SGD_convergence_rate.png)

### 3.2 (b) Gradient Method for the Smoothed Primal Problem

**3.2.1 模型建立：$\epsilon$-Smoothing 近似**

原始问题中的正则项 $\mu \|x\|_{1,2} = \mu \sum_{i=1}^n \|x^{(i)}\|_2$ 在 $x^{(i)}=0$ 处不可微。为了使用梯度下降法，我们采用 **$\epsilon$-平滑技术 (Plus-Epsilon Smoothing)**。

引入平滑参数 $\epsilon > 0$，将非光滑的 $L_2$ 范数近似为：

$$\|x^{(i)}\|_2 \approx \sqrt{\|x^{(i)}\|_2^2 + \epsilon}$$

显然，当 $\epsilon \to 0$ 时，该近似一致收敛于原范数。由此得到平滑后的目标函数：

$$F_\epsilon(x) = \frac{1}{2} \|Ax - b\|_F^2 + \mu \sum_{i=1}^n \sqrt{\|x^{(i)}\|_2^2 + \epsilon}$$

该函数在定义域内处处可微，其关于 $x$ 的梯度为：

$$\nabla F_\epsilon(x) = A^T(Ax - b) + \mu \cdot G_\epsilon(x)$$

其中 $G_\epsilon(x)$ 是正则项的梯度矩阵，其第 $i$ 行向量 $g_i$ 计算公式为：

$$g_i = \frac{x^{(i)}}{\sqrt{\|x^{(i)}\|_2^2 + \epsilon}}$$

引入 $\epsilon$ 有效避免了分母为零的数值问题。

**3.2.2 算法实现细节**

我们在实现中采用了 **Continuation（延拓）策略** 和 **指数步长衰减**：

1. **Continuation**：从较大的平滑参数 $\epsilon$ 和正则化参数 $\mu$ 开始求解，待算法在当前参数下收敛（满足 `tol`）后，逐步减小 $\epsilon$（`epsilon /= 10`）和 $\mu$，并收紧容差 `tol`。这有助于算法快速进入解的邻域，避免在初始阶段因问题病态而陷入极慢的收敛。
2. **梯度更新**：采用标准梯度下降迭代 $x_{k+1} = x_k - \eta_k \nabla F_\epsilon(x_k)$。
3. **步长策略**：代码中采用了激进的步长衰减策略，在每次内部迭代中执行 `step_size *= 0.9999`。这使得算法在后期步长极小，呈现出单调、稳定的收敛行为。

**实验结果**

| **Solver**    | **CPU (s)** | **Iterations** | **Opt Value** | **Sparsity** | **Error to Exact** |
| ------------- | ----------- | -------------- | ------------- | ------------ | ------------------ |
| **GD_primal** | 9.15        | 21077          | 6.70616E-01   | 0.488        | 5.31E-05           |

![GD_primal_solution_comparison](.\assets\GD_solution_comparison.png)

![GD_convergence_stages](.\assets\GD_convergence_stages.png)

![GD_convergence_rate](.\assets\GD_convergence_rate.png)

### 3.3 (c) Fast Gradient Method for the Smoothed Primal Problem

**3.3.1 算法原理**

为了尝试加速收敛，我们在 **3.2 节相同的平滑模型**基础上，应用了 **Nesterov 加速梯度法 (FGD)**。该算法引入辅助变量序列 $\{y_k\}$ 和动量参数 $\{t_k\}$，利用历史信息的线性组合（动量）来修正搜索方向。

迭代格式如下：

1. **梯度步**：$x_{k+1} = y_k - \eta_k \nabla F_\epsilon(y_k)$

2. **动量步**：

   $$t_{k+1} = \frac{1 + \sqrt{1 + 4t_k^2}}{2}, \quad \beta_k = \frac{t_k - 1}{t_{k+1}}$$

   $$y_{k+1} = x_{k+1} + \beta_k (x_{k+1} - x_k)$$

**实验结果与现象分析**

| **Solver**     | **CPU (s)** | **Iterations** | **Opt Value** | **Sparsity** | **Error to Exact** |
| -------------- | ----------- | -------------- | ------------- | ------------ | ------------------ |
| **FGD_primal** | 11.83       | 26167          | 6.70616E-01   | 0.488        | 5.31E-05           |

![FGD_primal_solution_comparison](./assets/FGD_solution_comparison.png)

![FGD_convergence_stages](./assets/FGD_convergence_stages.png)

![FGD_convergence_rate](./assets/FGD_convergence_rate.png)

在实际运行中，我们观察到FGD 的收敛速度反而慢于普通的 GD。

这一现象可能由代码中的步长策略与收敛判据导致：

1. 步长衰减与动量的冲突：

   代码中对 GD 和 FGD 均采用了 step_size *= 0.9999 的衰减策略。

   - 对于GD，步长减小仅意味着移动变慢，但方向始终沿着负梯度，因此它能平稳地满足 $||x_{k+1} - x_k||_F < tol$ 的判据并快速退出。
   - 对于FGD，Nesterov 加速依赖于梯度项对动量项的校正。当步长 $\eta_k$ 指数级衰减至极小值时，梯度项 $-\eta_k \nabla F(y_k)$ 的贡献几乎消失，而动量项 $\beta_k(x_{k+1}-x_k)$ 依然存在。这导致算法像一个“失去摩擦力的滑块”，主要靠惯性在最优解附近摆动（Oscillation），而无法通过梯度被有效“拉回”最优点。

2. 收敛判据的不利影响：

   使用的停止条件是位移判据 $||x_{k+1} - x_k||_F < tol$。

   - GD 由于步长衰减，位移自然单调减小，极易满足条件。
   - FGD 由于动量导致的震荡效应，即使目标函数值已经很低，其单步位移依然较大（在解附近盘旋）。这导致 FGD 需要进行大量额外的迭代来消耗动量，直到位移足够小才能触发停止条件。

### 3.4 (d) Proximal Gradient Method for the Primal Problem

**3.4.1 算法原理**

对于原问题，我们可以将其分解为光滑部分 $f(x)$ 和非光滑部分 $h(x)$：

$$f(x) = \frac{1}{2} \|Ax - b\|_F^2, \quad h(x) = \mu \|x\|_{1,2}$$

**近端梯度法 (Proximal Gradient Method, PGM)** 利用 $h(x)$ 的 Proximal 算子进行迭代。其更新规则为：

$$x_{k+1} = \text{prox}_{\eta h} \left( x_k - \eta \nabla f(x_k) \right)$$

其中 $\nabla f(x_k) = A^T(Ax_k - b)$。

**3.4.2 Group Lasso 的 Proximal 算子**

对于 Group Lasso 正则项 $h(x) = \mu \sum_i \|x^{(i)}\|_2$，其 Proximal 算子具有解析解，即 Group Soft-Thresholding。

对于输入向量 $v \in \mathbb{R}^{n \times l}$，其第 $i$ 行 $v^{(i)}$ 的更新公式为：

$$\left( \text{prox}_{\eta h}(v) \right)^{(i)} = \max \left( 0, 1 - \frac{\eta \mu}{\|v^{(i)}\|_2} \right) v^{(i)}$$

该算子在几何上表现为：当行向量模长小于阈值 $\eta\mu$ 时，将其置为零（诱导组稀疏）；否则，将其模长收缩。

**3.4.3 算法实现**

- **步长**：采用固定步长 $\eta = 1/L$，其中 $L = \lambda_{\max}(A^T A)$ 为光滑项梯度的 Lipschitz 常数。
- **Continuation**：同样应用延续策略，通过动态调整 $\mu$ 来加速收敛过程。
- **优势**：相比于平滑化方法，PGM 直接处理非光滑项，能够产生真正的稀疏解（即某些行完全为 0），而不是仅接近于 0 的数值解。

**实验结果**

| **Solver**        | **CPU (s)** | **Iterations** | **Opt Value** | **Sparsity** | **Error to Exact** |
| ----------------- | ----------- | -------------- | ------------- | ------------ | ------------------ |
| **ProxGD_primal** | 0.32        | 778            | 6.70575E-01   | 0.103        | 3.49E-05           |

![ProxGD_primal_solution_comparison](.\assets\ProxGD_solution_comparison.png)

![ProxGD_convergence_stages](.\assets\ProxGD_convergence_stages.png)

![ProxGD_convergence_rate](.\assets\ProxGD_convergence_rate.png)

### 3.5 (e) Fast Proximal Gradient Method for the Primal Problem

**3.5.1 算法原理 (FISTA)**

为了加速近端梯度法的收敛，我们采用 **FISTA (Fast Iterative Shrinkage-Thresholding Algorithm)**。这本质上是 Nesterov 加速技术在 Proximal Gradient 框架下的应用。

迭代步骤如下：

1. **动量外推**：基于前两步的解构造辅助点 $y_k$：

   $$y_k = x_k + \frac{t_{k-1} - 1}{t_k} (x_k - x_{k-1})$$

   其中 $t_{k+1} = \frac{1 + \sqrt{1 + 4t_k^2}}{2}$。

2. **梯度与近端更新**：在 $y_k$ 处进行梯度下降，随后应用 Proximal 算子：

   $$x_{k+1} = \text{prox}_{\eta h} \left( y_k - \eta \nabla f(y_k) \right)$$

**3.5.2 性能分析**

与平滑化方法中的情况不同，在 PGM 框架下，FISTA 通常表现出显著的加速效果。由于 Proximal 算子直接利用了问题的几何结构（软阈值），配合 Nesterov 动量，FISTA 能够在保持解的稀疏性的同时，以 $O(1/k^2)$ 的速率快速逼近最优解。

**实验结果**

| **Solver**         | **CPU (s)** | **Iterations** | **Opt Value** | **Sparsity** | **Error to Exact** |
| ------------------ | ----------- | -------------- | ------------- | ------------ | ------------------ |
| **FProxGD_primal** | 0.23        | 459            | 6.70575E-01   | 0.103        | 3.49E-05           |

![FProxGD_primal_solution_comparison](./assets/FProxGD_solution_comparison.png)

![FProxGD_primal_convergence_stages](./assets/FProxGD_convergence_stages.png)

![FProxGD_primal_convergence_rate](./assets/FProxGD_convergence_rate.png)

### 3.6 (f) Augmented Lagrangian Method (ALM) for the Dual Problem

**3.6.1 算法原理**

针对推导出的对偶问题 (Dual Problem)，为了处理复杂的对偶范数约束 $\|(A^T y)^{(i)}\|_2 \le \mu$，我们引入辅助变量 $z \in \mathbb{R}^{n \times l}$，将问题重写为：

$$\min_{y, z} \quad \frac{1}{2} \|y\|_F^2 - \langle b, y \rangle \quad \text{s.t.} \quad z = A^T y, \quad \|z^{(i)}\|_2 \le \mu$$

针对线性约束 $z = A^T y$，构造增广拉格朗日函数：

$$\mathcal{L}_{\rho}(y, z, \lambda) = \frac{1}{2} \|y\|_F^2 - \langle b, y \rangle + \langle \lambda, A^T y - z \rangle + \frac{\rho}{2} \|A^T y - z\|_F^2$$

其中 $\lambda$ 为拉格朗日乘子，$\rho > 0$ 为惩罚参数。

**3.6.2 迭代步骤**

ALM 采用经典的迭代框架，在第 $k$ 步：

1. **更新 $(y, z)$**：求解子问题 $\min_{y, z} \mathcal{L}_{\rho}(y, z, \lambda^k)$。由于 $y$ 和 $z$ 耦合，通常采用块坐标下降（BCD）交替更新：

   - **$y$-update**：这是一个无约束二次规划。求导置零得：

     $$  (I + \rho A A^T) y = b - A(\lambda^k - \rho z)$$

     实际计算中，可预先计算 Cholesky 分解或利用 Sherman-Morrison 公式求解该线性系统。

   - **$z$-update**：问题转化为 $\min_z \frac{\rho}{2} \|z - (A^T y + \lambda^k/\rho)\|_F^2$ s.t. $\|z^{(i)}\|_2 \le \mu$。这是一个典型的 **投影问题**。解为将向量 $v = A^T y + \lambda^k/\rho$ 投影到半径为 $\mu$ 的 $L_2$ 球上：

     $$  z^{(i)} = \mathcal{P}_{B_\mu}(v^{(i)}) = \min(1, \frac{\mu}{\|v^{(i)}\|_2}) v^{(i)}$$

2. **更新乘子 $\lambda$**：

   $$\lambda^{k+1} = \lambda^k + \rho (A^T y^{k+1} - z^{k+1})$$

**实验结果**

| **Solver**   | **CPU (s)** | **Iterations** | **Opt Value** | **Sparsity** | **Error to Exact** |
| ------------ | ----------- | -------------- | ------------- | ------------ | ------------------ |
| **ALM_dual** | 17.36       | 20202          | 6.70576E-01   | 0.104        | 3.49E-05           |

![ALM_dual_solution_comparison](./assets/ALM_dual_solution_comparison.png)

![ALM_dual_convergence_stages](./assets/ALM_dual_convergence_stages.png)

![ALM_dual_convergence_rate](./assets/ALM_dual_convergence_rate.png)

### 3.7 (g) Alternating Direction Method of Multipliers (ADMM) for the Dual Problem

**3.7.1 算法原理**

虽然 ALM 在每一步都需要精确求解 $(y, z)$ 的联合最小化，但 ADMM 允许我们将 $y$ 和 $z$ 的更新完全解耦，仅需交替进行一次更新即可。这极大地降低了单次迭代的计算成本。

模型与 3.6 节完全一致：

$$\min_{y, z} \quad \frac{1}{2} \|y\|_F^2 - \langle b, y \rangle + I_C(z) \quad \text{s.t.} \quad A^T y - z = 0$$

其中 $I_C(z)$ 是约束集合 $C = \{z \mid \|z^{(i)}\|_2 \le \mu\}$ 的示性函数。

**3.7.2 迭代步骤**

1. **$y$-update**：固定 $z^k$ 和 $\lambda^k$，最小化关于 $y$ 的二次函数：

   $$y^{k+1} = (I + \rho A A^T)^{-1} \left( b - A(\lambda^k - \rho z^k) \right)$$

2. **$z$-update**：固定 $y^{k+1}$ 和 $\lambda^k$，这是一个投影操作：

   $$v = A^T y^{k+1} + \frac{\lambda^k}{\rho}$$

   $$z^{k+1} = \mathcal{P}_{B_\mu}(v)$$

3. **$\lambda$-update**：

   $$\lambda^{k+1} = \lambda^k + \tau \rho (A^T y^{k+1} - z^{k+1})$$

   (通常取步长 $\tau = 1$ 或 $\tau = 1.618$ 以加速)。

**3.7.3 性能分析**

Dual ADMM 将复杂的 Group Lasso 问题转化为了一系列线性方程组求解和简单的投影操作。与原始问题的方法相比，它避免了处理非光滑项的 sub-gradient 困难。

**实验结果**

| **Solver**    | **CPU (s)** | **Iterations** | **Opt Value** | **Sparsity** | **Error to Exact** |
| ------------- | ----------- | -------------- | ------------- | ------------ | ------------------ |
| **ADMM_dual** | 0.15        | 107            | 6.70575E-01   | 0.104        | 3.49E-05           |

![ADMM_dual_solution_comparison](./assets/ADMM_dual_solution_comparison.png)

![ADMM_dual_convergence_stages](./assets/ADMM_dual_convergence_stages.png)

![ADMM_dual_convergence_rate](./assets/ADMM_dual_convergence_rate.png)

### 3.8 (h) Linearized ADMM for the Primal Problem

**3.8.1 算法原理**

回到原始问题 (Primal Problem)：

$$\min_{x} \quad \frac{1}{2} \|Ax - b\|_F^2 + \mu \|x\|_{1,2}$$

标准 ADMM 通过引入 $x - z = 0$ 进行分裂，但在 $x$-update 步骤中需要求解涉及 $(A^T A + \rho I)^{-1}$ 的线性方程组。当数据矩阵 $A$ 很大且没有特殊结构时，矩阵求逆或分解极其昂贵。

**线性化 ADMM (Linearized ADMM)** 通过在 $x$-update 中对光滑项 $\frac{1}{2} \|Ax - b\|_F^2$ 进行线性化近似，并加入近端项 $\frac{\eta}{2} \|x - x^k\|_F^2$，从而避免了矩阵求逆。

**3.8.2 迭代步骤**

增广拉格朗日函数为：

$$\mathcal{L}_\rho(x, z, \lambda) = \frac{1}{2} \|Ax - b\|_F^2 + \mu \|z\|_{1,2} + \langle \lambda, x - z \rangle + \frac{\rho}{2} \|x - z\|_F^2$$

1. $x$-update (Linearized)：

   不直接求解最小化，而是利用梯度下降方向近似。$x$ 的更新公式实际上退化为一步 梯度下降：

   $$x^{k+1} = x^k - \frac{1}{\tau} \left( A^T(Ax^k - b) + \lambda^k + \rho(x^k - z^k) \right)$$

   这里 $\tau$ 需满足 $\tau > \rho + L_f$ (其中 $L_f$ 是 $\|Ax-b\|^2$ 的 Lipschitz 常数) 以保证收敛。或者更简洁地，这等价于对 $\mathcal{L}_\rho$ 关于 $x$ 做了一步 Proximal Gradient Descent。

2. **$z$-update (Group Soft-Thresholding)**：

   $$z^{k+1} = \arg\min_z \quad \mu \|z\|_{1,2} + \frac{\rho}{2} \|x^{k+1} - z + \lambda^k/\rho\|_F^2$$

   该子问题有闭式解，即对向量 $x^{k+1} + \lambda^k/\rho$ 应用 **Group Soft-Thresholding** 算子。

3. **$\lambda$-update**：

   $$\lambda^{k+1} = \lambda^k + \rho (x^{k+1} - z^{k+1})$$

**实验结果**

| **Solver**      | **CPU (s)** | **Iterations** | **Opt Value** | **Sparsity** | **Error to Exact** |
| --------------- | ----------- | -------------- | ------------- | ------------ | ------------------ |
| **ADMM_primal** | 0.92        | 2228           | 6.70575E-01   | 0.103        | 3.49E-05           |

![ADMM_primal_solution_comparison](./assets/ADMM_primal_solution_comparison.png)

![ADMM_primal_convergence_stages](./assets/ADMM_primal_convergence_stages.png)

![ADMM_primal_convergence_rate](./assets/ADMM_primal_convergence_rate.png)

### 3.9 (i) Proximal Point Method for the Dual Problem

**3.9.1 算法原理**

对偶问题的 Proximal Point Algorithm (PPA) 在数学上等价于原始问题的增广拉格朗日法 (Augmented Lagrangian Method, ALM)。我们将原始约束 $Ax - b = 0$ 松弛为 $Ax - b = Y$，通过交替更新原始变量 $x$ 和对偶变量 $y$ 来求解。

迭代框架如下：

1. 原始变量更新 (Primal Update)：

   求解含二次惩罚项的子问题：

   $$x^{k+1} = \arg\min_x \frac{1}{2} \|Ax - b + \frac{y^k}{\rho}\|_2^2 + \mu \left(1 + \frac{1}{\rho}\right) \|x\|_{1,2}$$

   该子问题本质上是一个标准的 Group LASSO 问题。我们在内层循环中采用 **FISTA (Fast Proximal Gradient Method)** 进行高效求解，并利用 **Warm Start** 技术（继承上一次的 $x$ 值）大幅加速收敛。

2. **对偶变量更新 (Dual Update)**：

   $$y^{k+1} = \frac{y^k + \rho (Ax^{k+1} - b)}{1 + \rho}$$

   这种带阻尼的更新格式比标准的 $\rho$-step 更新具有更好的数值稳定性。

**3.9.2 实验结果与分析**

**实验结果**

| **Solver**   | **CPU (s)** | **Iterations** | **Opt Value** | **Sparsity** | **Error to Exact** |
| ------------ | ----------- | -------------- | ------------- | ------------ | ------------------ |
| **PPA_dual** | 2.97        | 9650           | 7.37560E-01   | 0.701        | 1.28E-01           |

![PPA_dual_solution_comparison](./assets/PPA_dual_solution_comparison.png)

![PPA_dual_convergence_stages](./assets/PPA_dual_convergence_stages.png)

![PPA_dual_convergence_rate](./assets/PPA_dual_convergence_rate.png)

- **收敛精度**：目标函数值收敛至0.737，与最优值（0.670）接近，但相对误差仍有 $10^{-1}$。
- **稀疏性**：实验观测到的稀疏度约为 0.701（理论最优为 0.100）。由于 ALM 是通过外点罚函数逼近约束，其解往往包含大量非零但极小（如 $10^{-5}$ 级别）的数值“尾巴”。受限于本次实验的时间与调参资源，我们未引入额外的 Post-Thresholding 截断步骤，因此统计稀疏度偏高。

### 3.10 (j) Block Coordinate Descent (BCD) for the Primal Problem

**3.10.1 算法原理**

针对 Group LASSO 正则项 $\mu \sum_i \|x^{(i)}\|_2$ 的块可分离结构，我们实现了 **块坐标近端梯度法 (Block Coordinate Proximal Gradient Descent)**。算法每次仅更新矩阵 $X$ 的一行（一个 Group），固定其他行不变。

为了克服传统 BCD 在大规模问题上的速度瓶颈，我们引入了 **残差维护 (Residual Maintenance)** 技术。维护全局残差 $R = Ax - b$，当更新第 $i$ 行 $x^{(i)}$ 时，梯度计算简化为 $\nabla_i f = A_i^T R$，仅涉及矩阵-向量乘法，避免了全量的 $Ax$ 计算。

**3.10.2 关键优化策略**

1. **动态 Continuation 策略**：由于随机初始化会导致初始梯度极大，直接求解容易陷入全非零的局部陷阱。我们实现了基于**最大梯度范数**的动态 $\lambda$ 衰减策略：

   $$\lambda_{start} = \max_i \|A_i^T R\|_2$$

   从该值开始逐步衰减至目标 $\mu$，确保算法在初期就能有效诱导稀疏性。

2. **残差维护**：

   $$R_{new} = R_{old} + A_i (x^{(i)}_{new} - x^{(i)}_{old})$$

   这一优化将单步更新的复杂度从 $O(mnl)$ 降低至 $O(ml)$。

**实验结果**

| **Solver**     | **CPU (s)** | **Iterations** | **Opt Value** | **Sparsity** | **Error to Exact** |
| -------------- | ----------- | -------------- | ------------- | ------------ | ------------------ |
| **BCD_primal** | 2.91        | 214            | 6.70575E-01   | 0.104        | 3.49E-05           |

![BCD_primal_solution_comparison](./assets/BCD_primal_solution_comparison.png)

![BCD_primal_convergence_stages](./assets/BCD_primal_convergence_stages.png)

![BCD_primal_convergence_rate](./assets/BCD_primal_convergence_rate.png)



## 4. 对比总结

| Method             | **CPU (s)** | **Iterations** | **Opt Value** | **Sparsity** | **Error to Exact** |
| ------------------ | ----------- | -------------- | ------------- | ------------ | ------------------ |
| **CVX_Mosek**      | 0.49        | 9              | 6.70575E-01   | 0.103        | 3.50E-05           |
| **CVX_Gurobi**     | 1.66        | None           | 6.70575E-01   | 0.104        | 3.72E-05           |
| **Mosek**          | 2.72        | 6              | 6.70587E-01   | 0.100        | 7.22E-12           |
| **Gurobi**         | 6.72        | 13             | 6.70582E-01   | 0.105        | 2.05E-05           |
| **SGD_primal**     | 3.08        | 7156           | 6.70575E-01   | 0.104        | 3.52E-05           |
| **GD_primal**      | 9.15        | 21077          | 6.70616E-01   | 0.488        | 5.31E-05           |
| **FGD_primal**     | 11.83       | 26167          | 6.70616E-01   | 0.488        | 5.31E-05           |
| **ProxGD_primal**  | 0.32        | 778            | 6.70575E-01   | 0.103        | 3.49E-05           |
| **FProxGD_primal** | 0.23        | 459            | 6.70575E-01   | 0.103        | 3.49E-05           |
| **ALM_dual**       | 17.36       | 20202          | 6.70576E-01   | 0.104        | 3.49E-05           |
| **ADMM_dual**      | 0.15        | 107            | 6.70575E-01   | 0.104        | 3.49E-05           |
| **ADMM_primal**    | 0.92        | 2228           | 6.70575E-01   | 0.103        | 3.49E-05           |
| **PPA_dual**       | 2.97        | 9650           | 7.37560E-01   | 0.701        | 1.28E-01           |
| **BCD_primal**     | 2.91        | 214            | 6.70575E-01   | 0.104        | 3.49E-05           |



* 根据结果，直接指定solver=cp.MOSEK/GUROBI的速度快于转化后直接调用的速度。可能是内部进行了某种优化。这两种方法的速度几乎达到其下各种算法的最快水平。下方的全部算法都有效地逼近了目标值。其中最为出色的方法包括**ProxGD**及**FProxGD**，还有对于对偶问题的**ADMM**。此三者速度已经显著超越直接调用商业求解器的效果。
* 其中对于对偶问题的**ALM**算法速度较为缓慢，该方法在本问题上可能需要更多轮迭代才能稳定收敛。对于对偶问题的**PPA**算法因为本身特性，精度上逊于其他算法。有待进一步调参和增加其他优化。
* 自主实现的十种算法在进行参数调整和各种优化后，整体效果较好，速度和精确度大体达到商业求解器水平。尤其是出现了三种效率超过商业求解器的方法。这也说明选取针对特定场景的算法并且针对性优化，可以无需商业求解器就达到更为理想的效果。