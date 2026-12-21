import find_illegal as fi
import networkx as nx
import numpy as np
from networkx.algorithms.graphical import is_valid_degree_sequence_erdos_gallai
import itertools
import math
# 计算节点数为N时，合法图中 拉普拉斯矩阵最大特征值最小的那个图 所 对应的 图结构
B = 50
def find_min_lambda_G_and_degree(N):
    graphs = fi.generate_graphs(N)

    # 记录最小的最大特征值及对应的图
    max_val = float('-inf')
    best_graph = None
    degree_sequence = []
    max_lambda = 0
    second_lambda = 0

    # 遍历所有生成的图/
    for G in graphs:
        max_lambda1, second_lambda1 = compute_max_eigen(G)
        value = math.pi / (2 * max_lambda1) + B * second_lambda1

        if value > max_val:
            max_lambda = max_lambda1
            second_lambda = second_lambda1
            best_graph = G  # 记录该图
            degree_sequence = [d for _, d in sorted(best_graph.degree())]
            print(degree_sequence)

    return  max_lambda,degree_sequence,second_lambda


def compute_max_eigen(G):
    # 计算拉普拉斯矩阵
    L = nx.laplacian_matrix(G).toarray()

    # 计算特征值（实部）
    eigenvalues = np.linalg.eigvals(L).real

    # 排序特征值，升序排列
    eigenvalues_sorted = np.sort(eigenvalues)

    max_lambda = eigenvalues_sorted[-1]       # 最大特征值
    second_lambda = eigenvalues_sorted[1]     # 第二小特征值（代数连通度）

    return max_lambda, second_lambda

# min_lambda,degree_sequence,second_lambda = find_min_lambda_G_and_degree(5)
# print(min_lambda,second_lambda)