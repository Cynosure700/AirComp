import scipy.linalg
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as font_manager

plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
plt.rcParams['axes.unicode_minus'] = False    # 解决坐标轴负号显示问题

# 生成20阶 Pascal A矩阵
n = 20
A = scipy.linalg.pascal(n)

#矩阵B
B = np.array([20,210,1540,8855,42504,177100,657800,2220075,6906900,20030010,54627300,141120525,
              347373600,818809200,1855967520,4059928950,8597496600,17672631900,35345263800,68923264410])

x =  np.array([0.5 for i in range(20)])   # 初值

iterations = 100000
tolerance = 1e-6
convergence = []  #存储误差

# Gauss-Seidel 迭代法
for k in range(iterations):
    x_old = x.copy()
    for i in range(n):
        sum1 = np.dot(A[i, :i], x[:i])
        sum2 = np.dot(A[i, i + 1:], x_old[i + 1:])
        x[i] = (B[i] - sum1 - sum2) / A[i, i]

    # 记录每次迭代的误差
    error = np.linalg.norm(x - x_old, ord=np.inf)
    convergence.append(error)

    # 检查是否达到收敛条件
    if error < tolerance:
        break

# 绘制收敛曲线
plt.figure(figsize=(10, 6))
plt.plot(convergence, linestyle='-', color='r', label="误差")
plt.yscale('log')
plt.xlabel('迭代次数')
plt.ylabel('误差 (以log为底)')
plt.title('Gauss-Seidel 迭代法')
plt.legend()
plt.grid(True)
print("返回最终解x :", x)
print("最终误差为：",convergence[len(convergence)-1])
plt.show()

