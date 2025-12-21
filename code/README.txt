python == 3.8.19
cvxpy == 1.5.2
gurobipy == 11.0.3
mosek == 10.2.17
numpy == 1.24.3
matplotlib == 3.2.2

最直接的复现办法是配备对应环境后，在visualize.ipynb中直接执行单元格
接口上，为了可视化功能增加了默认为False的return_history参数，设为True会增加返回历史数据，否则按题目要求返回x, iter, out
有些函数增加了其他参数，多为方便调试修改的常数，可参看visualize.ipynb中的设置