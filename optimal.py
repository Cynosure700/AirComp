import math
import numpy as np
from matplotlib import pyplot as plt

# 定义目标函数
def f(x):
    return 100 * (x[1] - x[0] ** 2) ** 2 + (1 - x[0]) ** 2


# 定义目标函数的梯度
def gradient(x):
    df_dx0 = -400 * x[0] * (x[1] - x[0] ** 2) - 2 * (1 - x[0])
    df_dx1 = 200 * (x[1] - x[0] ** 2)
    return np.array([df_dx0, df_dx1])


# 黄金分割法进行一维搜索
def golden_section_search(f_alpha, a, b, tol=1e-5):
    inv_phi = (np.sqrt(5) - 1) / 2  # 1/黄金比例
    inv_phi_sq = (3 - np.sqrt(5)) / 2  # 黄金比例平方

    # 初始化
    h = b - a
    if h <= tol:
        return (a + b) / 2

    n = int(np.ceil(np.log(tol / h) / np.log(inv_phi)))
    c = a + inv_phi_sq * h
    d = a + inv_phi * h

    f_c = f_alpha(c)
    f_d = f_alpha(d)

    for _ in range(n - 1):
        if f_c < f_d:
            b = d
            d = c
            c = a + inv_phi_sq * (b - a)
            f_d = f_c
            f_c = f_alpha(c)
        else:
            a = c
            c = d
            d = a + inv_phi * (b - a)
            f_c = f_d
            f_d = f_alpha(d)

    if f_c < f_d:
        return (a + d) / 2
    else:
        return (c + b) / 2


list_x =[]
# 最速下降法实现（带一维搜索）
def gradient_descent(f, gradient, x_init, tolerance=1e-6, max_iter=10000):
    x = x_init
    for i in range(max_iter):
        grad = gradient(x)
        direction = -grad  # 沿梯度的负方向

        # 一维搜索函数，输入为步长 alpha
        f_alpha = lambda alpha: f(x + alpha * direction)

        # 使用黄金分割法找到最优步长
        step_size = golden_section_search(f_alpha, 0, 1)

        # 更新参数
        x_new = x + step_size * direction

        # 检查是否收敛
        if np.linalg.norm(grad) < tolerance:
            print(f"Converged in {i+1} iterations.")
            break

        x = x_new
        list_x.append(x_new)

    return x, f(x)


# 初始点
x_init = np.array([0, 0])
list_x.append(x_init)
# 调用最速下降法
x_min, f_min = gradient_descent(f, gradient, x_init)

print(f"最终的极小值点为: {x_min}")
print(f"最终得到的极小值为: {f_min}")

x0 = [i for i in range(1,len(list_x)+1)]
y0 = [list_x[i][0] for i in range(0,len(list_x))]
y1 = [list_x[i][1] for i in range(0,len(list_x))]
plt.plot(x0, y0, label="x0",linewidth=1)
plt.plot(x0, y1, label="x1",linewidth=1)
plt.legend()
plt.show()