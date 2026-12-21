import numpy as np
import matplotlib.pyplot as plt
import scipy.linalg

plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
plt.rcParams['axes.unicode_minus'] = False    # 解决坐标轴负号显示问题

# 生成 A and B
n = 20
A = scipy.linalg.pascal(n)
B = np.array([20, 210, 1540, 8855, 42504, 177100, 657800, 2220075, 6906900, 20030010,
              54627300, 141120525, 347373600, 818809200, 1855967520, 4059928950,
              8597496600, 17672631900, 35345263800, 68923264410])

# 初始化参数
x =  np.array([0.5 for i in range(20)])
iterations = 100000
tolerance = 1e-6
convergence = []

# 最速下降法
for k in range(iterations):
    # 计算梯度
    r = A @ x - B  # r_k = A x_k - B

    # 计算 alpha_k
    alpha = (r.T @ r) / (r.T @ A @ r)

    # 更新x
    x = x - alpha * r

    # 计算误差
    error = np.linalg.norm(r, ord=2)
    convergence.append(error)

    # Check convergence
    if error < tolerance:
        break

# 画图
plt.figure(figsize=(10, 6))
plt.plot(convergence, linestyle='-', color='r', label="误差")
plt.yscale('log')
plt.xlabel('迭代次数')
plt.ylabel('误差 (以log为底)')
plt.title('最速下降法')
plt.legend()
plt.grid(True)
print("返回最终解x :", x)
print("最终误差为：",convergence[len(convergence)-1])
plt.show()


