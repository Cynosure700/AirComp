import numpy as np
import matplotlib.pyplot as plt
import scipy.linalg

plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
plt.rcParams['axes.unicode_minus'] = False    # 解决坐标轴负号显示问题
# 生成 20 阶 Pascal 矩阵 A
n = 20
A = scipy.linalg.pascal(n)

# 定义矩阵 B
B = np.array([20, 210, 1540, 8855, 42504, 177100, 657800, 2220075, 6906900, 20030010,
              54627300, 141120525, 347373600, 818809200, 1855967520, 4059928950,
              8597496600, 17672631900, 35345263800, 68923264410])

# 初始化
x =  np.array([0.5 for i in range(20)])  # 初始解
r = B - A @ x  # 初始残差
p = r.copy()  # 初始搜索方向
rs_old = r @ r  # 残差的平方
convergence = []  # 记录收敛情况

# 共轭梯度法迭代
iterations = 100000
tolerance = 1e-6

for k in range(iterations):
    Ap = A @ p  # 计算 A * p
    alpha = rs_old / (p @ Ap)  # 计算步长
    x += alpha * p  # 更新解
    r -= alpha * Ap  # 更新残差
    rs_new = r @ r  # 计算新的残差平方

    # 记录收敛情况
    convergence.append(np.sqrt(rs_new))

    # 检查收敛条件
    if np.sqrt(rs_new) < tolerance:
        break

    beta = rs_new / rs_old  # 计算新的方向系数
    p = r + beta * p  # 更新搜索方向
    rs_old = rs_new  # 更新旧的残差平方

# 绘制收敛曲线
plt.figure(figsize=(10, 6))
plt.plot(convergence, linestyle='-', color='b', label="误差")
plt.yscale('log')
plt.xlabel('迭代次数')
plt.ylabel('误差 (以log为底)')
plt.title('共轭梯度法')
plt.legend()
plt.grid(True)
print("返回最终解x :", x)
print("迭代次数为：",len(convergence))
print("最终误差为：",convergence[len(convergence)-1])
plt.show()

