import numpy as np
import networkx as nx

# 创建一个简单的图


def compute_eigen(list):
    # 创建一个简单的图
    G = nx.Graph()
    G.add_edges_from(list)

    # 计算拉普拉斯矩阵
    L = nx.laplacian_matrix(G).toarray()

    # 计算特征值
    eigenvalues = np.linalg.eigvals(L)

    return eigenvalues
