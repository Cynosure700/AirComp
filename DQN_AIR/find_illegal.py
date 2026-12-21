import networkx as nx
import numpy as np
from networkx.algorithms.graphical import is_valid_degree_sequence_erdos_gallai
import itertools
import math
# 使用 Havel-Hakimi 构造所有图的候选（非穷尽）  合法图 构造的是 [i, i, ..., i] 的正则图



B = 50
def generate_graphs(N):
    valid_graphs = []

    for i in range(1, N):  # 遍历可能的度数
        deg_seq = [i] * N  # 生成正则度数序列
        if is_valid_degree_sequence_erdos_gallai(deg_seq):  # 判断能否构造简单图
            try:
                G = nx.havel_hakimi_graph(deg_seq)
                if nx.is_connected(G):
                    is_new = True
                    for H in valid_graphs:
                        if nx.is_isomorphic(G, H):
                            is_new = False
                            break
                    if is_new:
                        valid_graphs.append(G)
            except:
                continue

        # 尝试降低最后一个节点的度数，确保仍然是合法的图
        modified_seq = deg_seq.copy()
        modified_seq[-1] -= 1
        if is_valid_degree_sequence_erdos_gallai(modified_seq):
            try:
                G = nx.havel_hakimi_graph(modified_seq)
                if nx.is_connected(G):
                    is_new = True
                    for H in valid_graphs:
                        if nx.is_isomorphic(G, H):
                            is_new = False
                            break
                    if is_new:
                        valid_graphs.append(G)
            except:
                continue

    return valid_graphs

# 计算拉普拉斯矩阵的特征值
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

# # 生成图
# graphs = generate_graphs(5)
# print(f"共找到 {len(graphs)} 个不同的连通图结构")
#
# # 记录最小的最大特征值及对应的图
# max_val = float('-inf')
# best_graph = None
#
# # 遍历所有生成的图
# for G in graphs:
#     max_lambda,second_lambda = compute_max_eigen(G)
#     value = math.pi/(2*max_lambda) + B * second_lambda
#
#     if value > max_val:
#         min_lambda = max_lambda
#         best_graph = G  # 记录该图
#         degree_sequence = [d for _, d in sorted(best_graph.degree())]
#         print(degree_sequence)
#
# # 遍历每个图并计算其拉普拉斯矩阵特征值
# for i, G in enumerate(graphs):
#     eigenvalues = compute_max_eigen(G)
#     print(f"图 {i+1} 的拉普拉斯矩阵特征值：", eigenvalues)