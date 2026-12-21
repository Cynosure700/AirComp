import numpy as np
import networkx as nx

# 返回特征值

# 找符合节点要求
N = 10

G = np.full((N, N), -1)  # 非对角线元素为-1


def compute_eigen(G):
    # 计算拉普拉斯矩阵
    L = nx.laplacian_matrix(G).toarray()

    # 计算特征值
    eigenvalues = np.linalg.eigvals(L)

    return eigenvalues


compute_eigen(G)