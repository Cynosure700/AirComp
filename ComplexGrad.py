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


# 黄金分割法用于一维线搜索确定步长
def golden_section_search(f_alpha, a=0, b=1, tol=1e-5):
    ratio = (np.sqrt(5) - 1) / 2
    c = b - ratio * (b - a)
    d = a + ratio * (b - a)
    while abs(b - a) > tol:
        if f_alpha(c) < f_alpha(d):
            b = d
        else:
            a = c
        c = b - ratio * (b - a)
        d = a + ratio * (b - a)
    return (a + b) / 2


# 共轭梯度法实现
list_x = []
def conjugate_gradient(f, gradient, x_init, tolerance=1e-6, max_iter=10000):
    x = x_init
    grad = gradient(x)
    p = -grad  # 初始方向为负梯度方向
    for i in range(max_iter):
        # 一维线搜索确定步长 α_k
        f_alpha = lambda alpha: f(x + alpha * p)
        alpha = golden_section_search(f_alpha)

        # 更新 x
        x_new = x + alpha * p
        list_x.append(x_new)
        # 检查收敛条件
        grad_new = gradient(x_new)
        if np.linalg.norm(grad_new) < tolerance:
            print(f"Converged in {i+1} iterations.")
            break

        # 计算 beta_k
        beta = np.dot(grad_new, grad_new) / np.dot(grad, grad)

        # 更新方向 p_k+1
        p = -grad_new + beta * p

        # 更新 x 和梯度
        x = x_new
        grad = grad_new

    return x, f(x)


# 初始点
x_init = np.array([0, 0])
list_x.append(x_init)
# 调用共轭梯度法
x_min, f_min = conjugate_gradient(f, gradient, x_init)

print(f"最终的极小值点为: {x_min}")
print(f"最终得到的极小值为: {f_min}")

x0 = [i for i in range(1,len(list_x)+1)]
y0 = [list_x[i][0] for i in range(0,len(list_x))]
y1 = [list_x[i][1] for i in range(0,len(list_x))]
plt.plot(x0, y0,'*',label="x0",linewidth=1)
plt.plot(x0, y1,'.' ,label="x1",linewidth=1)
plt.legend()
plt.show()