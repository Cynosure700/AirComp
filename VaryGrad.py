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


# 黄金分割法进行一维搜索确定步长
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

list_x = []
# DFP算法实现，使用一维搜索确定步长

def dfp_with_line_search(f, gradient, x_init, tolerance=1e-6, max_iter=10000):
    x = x_init
    n = len(x)
    H = np.eye(n)  # 初始化Hessian逆矩阵为单位矩阵
    for i in range(max_iter):
        grad = gradient(x)

        # 计算搜索方向 p_k = -H_k * ∇f(x_k)
        p = -np.dot(H, grad)

        # 定义沿方向 p 的线搜索目标函数
        f_alpha = lambda alpha: f(x + alpha * p)

        # 使用黄金分割法进行线搜索确定步长 α
        alpha = golden_section_search(f_alpha)

        # 更新 x
        x_new = x + alpha * p
        list_x.append(x_new)
        # 检查收敛条件
        if np.linalg.norm(grad) < tolerance:
            print(f"Converged in {i+1} iterations.")
            break

        # 计算更新量
        s = x_new - x
        y = gradient(x_new) - grad

        # 更新Hessian逆矩阵的近似值
        rho = 1.0 / np.dot(s, y) if np.dot(s, y) != 0 else 0

        # DFP更新公式
        term1 = np.outer(s, s) / np.dot(s, y)
        Hy = np.dot(H, y)
        term2 = np.outer(Hy, Hy) / np.dot(y, Hy)
        H = H + term1 - term2

        x = x_new

    return x, f(x)


# 初始点
x_init = np.array([0, 0])
list_x.append(x_init)
# 调用DFP算法，使用黄金分割法确定步长
x_min, f_min = dfp_with_line_search(f, gradient, x_init)

print(f"最终的极小值点为: {x_min}")
print(f"最终得到的极小值为: {f_min}")

x0 = [i for i in range(1,len(list_x)+1)]
y0 = [list_x[i][0] for i in range(0,len(list_x))]
y1 = [list_x[i][1] for i in range(0,len(list_x))]
plt.plot(x0, y0,'*',label="x0",linewidth=1)
plt.plot(x0, y1,'.' ,label="x1",linewidth=1)
plt.legend()
plt.show()