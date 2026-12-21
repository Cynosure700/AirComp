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


# 定义目标函数的Hessian矩阵
def hessian(x):
    d2f_dx0x0 = 1200 * x[0] ** 2 - 400 * x[1] + 2
    d2f_dx0x1 = -400 * x[0]
    d2f_dx1x0 = -400 * x[0]
    d2f_dx1x1 = 200
    return np.array([[d2f_dx0x0, d2f_dx0x1],
                     [d2f_dx1x0, d2f_dx1x1]])


# 牛顿法实现
def newton_method(f, gradient, hessian, x_init, tolerance=1e-6, max_iter=10000):
    x = x_init
    for i in range(max_iter):
        grad = gradient(x)
        hess = hessian(x)

        # 求解 H(x_k) p_k = -∇f(x_k)  需要判断是否可逆
        try:
            p = np.linalg.solve(hess, -grad)  # 使用solve函数解方程
        except np.linalg.LinAlgError:
            print("Hessian matrix is singular. Exiting.")
            break

        # 更新变量
        x_new = x + p
        list_x.append(x_new)
        # 检查收敛条件
        if np.linalg.norm(grad) < tolerance:
            print(f"Converged in {i+1} iterations.")
            break

        x = x_new

    return x, f(x)


# 初始点
list_x = []
x_init = np.array([0, 0])
list_x.append(x_init)
# 调用牛顿法
x_min, f_min = newton_method(f, gradient, hessian, x_init)

print(f"最终的极小值点为: {x_min}")
print(f"最终得到的极小值为: {f_min}")

x0 = [i for i in range(1,len(list_x)+1)]
y0 = [list_x[i][0] for i in range(0,len(list_x))]
y1 = [list_x[i][1] for i in range(0,len(list_x))]
plt.plot(x0, y0,'*',label="x0",linewidth=1)
plt.plot(x0, y1,'.' ,label="x1",linewidth=1)
plt.legend()
plt.show()