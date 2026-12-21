import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
plt.rcParams['axes.unicode_minus'] = False    # 解决坐标轴负号显示问题

# 定义微分方程
def f(x, y):
    return np.exp(-(x + y)) * np.sin(x * y)


# 欧拉显示方法
def eulerMethod(f, x0, y0, b, h):
    x = np.arange(x0, b + h, h)
    y = np.zeros(len(x))
    y[0] = y0
    for i in range(1, len(x)):
        y[i] = y[i - 1] + h * f(x[i - 1], y[i - 1])
    return x, y


# 预估-校正法
def predictorCorrectorMethod(f, x0, y0, b, h):
    x = np.arange(x0, b + h, h)
    y = np.zeros(len(x))
    y[0] = y0
    for i in range(1, len(x)):
        y_star = y[i - 1] + h * f(x[i - 1], y[i - 1])  # 预估
        y[i] = y[i - 1] + (h / 2) * (f(x[i - 1], y[i - 1]) + f(x[i], y_star))  # 校正
    return x, y


# 4阶Runge-Kutta 方法
def rungeKutta4th(f, x0, y0, b, h):
    x = np.arange(x0, b + h, h)
    y = np.zeros(len(x))
    y[0] = y0
    for i in range(1, len(x)):
        k1 = f(x[i - 1], y[i - 1])
        k2 = f(x[i - 1] + h / 2, y[i - 1] + h / 2 * k1)
        k3 = f(x[i - 1] + h / 2, y[i - 1] + h / 2 * k2)
        k4 = f(x[i - 1] + h, y[i - 1] + h * k3)
        y[i] = y[i - 1] + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x, y


# 设置初值和区间
x0, y0 = 0, 1  # 初值
b = 1  # 区间右端点
step_sizes = [0.5,0.2, 0.1, 0.05]  # 不同步长

# 比较不同方法和步长下的数值解
plt.figure(num=1,figsize=(12, 8))

# 数值解（不同方法与步长）
for h in step_sizes:
    # 欧拉法
    x_euler, y_euler = eulerMethod(f, x0, y0, b, h)
    plt.plot(x_euler, y_euler, marker='o', label=f"(h={h})")

# 图形设置
plt.xlabel("x")
plt.ylabel("y")
plt.title("欧拉显示方法在不同步长下的比较")
plt.legend()
plt.grid()


plt.figure(num=2,figsize=(12, 8))
for h in step_sizes:
    # 预估-校正法
    x_pc, y_pc = predictorCorrectorMethod(f, x0, y0, b, h)
    plt.plot(x_pc, y_pc, marker='s', label=f"(h={h})")

# 图形设置
plt.xlabel("x")
plt.ylabel("y")
plt.title("预估-校正方法在不同步长下的比较")
plt.legend()
plt.grid()

plt.figure(num=3,figsize=(12, 8))
for h in step_sizes:
    # Runge-Kutta 4th
    x_rk4, y_rk4 = rungeKutta4th(f, x0, y0, b, h)
    plt.plot(x_rk4, y_rk4, marker='^', label=f"(h={h})")

# 图形设置
plt.xlabel("x")
plt.ylabel("y")
plt.title("4阶Runge-Kutta方法在不同步长下的比较")
plt.legend()
plt.grid()
plt.show()