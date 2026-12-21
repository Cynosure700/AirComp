import numpy as np
from scipy.optimize import minimize
from matplotlib import pyplot as plt


plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
plt.rcParams['axes.unicode_minus'] = False    # 解决坐标轴负号显示问题

# 自定义常数
alpha = np.deg2rad(5)  # 将角度转换为弧度
F_max = 700
pi_custom = 50  # 自定义π值，不是圆周率
tau = 785


# 目标函数
def objective(x):
    x1, x2, x3 = x
    cos_alpha = np.cos(alpha)
    return (x1 * (x3 + 2) / cos_alpha) * x2 ** 2


# 惩罚函数
def penalty_function(x):
    x1, x2, x3 = x
    p = 0.4 * x1  # 定义 p
    c = x1 / x2  # 定义 c

    g1 = x1 - x2 - 22
    g2 = 42 - x1 - x2
    g3 = x3 * p + 2 * x2 - 110
    g4 = 130 - x3 * p - 2 * x2
    g5 = np.arctan(p / (pi_custom * x1)) - alpha
    g6 = np.deg2rad(10) - np.arctan(p / (pi_custom * x1))
    g7 = tau - ((4 * c - 1) / (4 * c - 4) + 0.615 / c) * (8 * F_max * x1 / (pi_custom * x2 ** 3))

    # 约束函数集合
    constraints = [g1, g2, g3, g4, g5, g6, g7]

    # 计算惩罚项
    penalty = 0
    for g in constraints:
        if g >= 0:
            penalty -= 1/g  # 对数惩罚
    return penalty


# 目标函数 + 惩罚
def objective_with_penalty(x, penalty_coefficient):
    return objective(x) - penalty_coefficient * penalty_function(x)


# 初始猜测值
x0 = [0, 0, 0]  # 初始值 (x1, x2, x3)

# 优化参数
penalty_coefficient = 1.0
tolerance = 1e-8
max_iterations = 100

# 优化过程
solutions = []
objective_values = []

for i in range(max_iterations):
    result = minimize(objective_with_penalty, x0, args=(penalty_coefficient,), method='SLSQP',
                      bounds=[(1, 50), (1, 50), (1, 50)])

    # 保存优化结果
    solutions.append(result.x)
    objective_values.append(result.fun)

    # 打印当前状态
    print(f"迭代次数 {i}: x = {result.x}, 目标函数 = {result.fun}, 惩罚项 = {penalty_function(result.x)}")

    # 检查收敛性
    if result.success and abs(penalty_function(result.x)) < tolerance:
        print("Optimal solution found:", result.x)
        break

    # 增加惩罚强度
    penalty_coefficient *= 0.5
    x0 = result.x

# 可视化结果
solutions = np.array(solutions)

# 绘制优化路径
plt.figure(figsize=(10, 6))
plt.plot(range(len(objective_values)), objective_values, marker='o', label='目标函数值')
plt.xlabel('迭代次数')
plt.ylabel('目标函数值')
plt.title('迭代图')
plt.legend()
plt.grid()
plt.show()