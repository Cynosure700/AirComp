import numpy as np
import random as rm

# 幂迭代法
def power_iteration(A, num_iter=1000):
    n = A.shape[0]
    x = np.random.rand(n)
    y = x / np.max(np.abs(x))  # 初始向量标准化
    lambda_pre = np.max(np.abs(x))

    for i in range(num_iter):
        # 计算 A * v
        x = np.dot(A, y)
        # 归一化 x_k
        y = x / np.max(np.abs(x))
        # 计算最大特征值
        lambda_max = np.max(np.abs(x))

        if np.allclose(lambda_max, lambda_pre,rtol=1e-7, atol=1e-10, equal_nan=False):  # 判断是否收敛
            print(i)
            break
        lambda_pre = lambda_max

    return lambda_max


