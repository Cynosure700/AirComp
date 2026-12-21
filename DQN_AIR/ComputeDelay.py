import math
import numpy as np
import find_degree_sequence as fds
import OptimalT as OT

#D = 128 * 1024 * 8 # 数据量  128KB  128 * 1024字节
B = pow(10,6) # 带宽
P_sigma = pow(10,-9) #噪声功率
P = 1  # 发射功率
H = 10  # 信道数
C = (B/H) * math.log(1 + P/P_sigma,2) # 信道容量
#T = (D / C) * pow(10,3)  # 传输一次数据需要的时间  ms为单位

p = 0.0124  # 基于正态分布得到的结果

A = 50
def computeDelay(N,D):
    best_t = OT.optimize_function_t(N,D)
    lambda_max,list_i,second_lambda = fds.find_min_lambda_G_and_degree(N)
    #T = (D / C) * pow(10,3)  # 传输一次数据需要的时间  ms为单位
    list_max_time_air = []  # 存储每个节点的最大传输时延 考虑空中计算
    # 计算个节点的最大传输时延 考虑空中计算
    for nodeNum in list_i:
        p_i = 1 - pow((1-p),nodeNum)  # 时间不同步概率
        Q_i = 1 / (1-p_i)  # 等比数列求和
        D_t = C * H * best_t
        T_i = math.ceil(N * D/D_t)*best_t*Q_i * pow(10,3)
        #T_i = (math.ceil((N-1)/H) + 1) * Q_i * T
        list_max_time_air.append(T_i)
    tao_ij_max_air = max(list_max_time_air)

    tao_G = math.pi / (2 * lambda_max) * pow(10, 3)
    return tao_G - tao_ij_max_air + A * second_lambda, tao_ij_max_air, tao_G + A * second_lambda, tao_G, A * second_lambda, tao_G - tao_ij_max_air

def mst_laplacian_stats(N):
    """
    输入:
        N : 节点数 (N >= 1)

    输出:
        lambda_max            : 拉普拉斯矩阵最大特征值
        degrees               : 每个节点的度 (list)
        lambda_second_largest  : 倒数第二大特征值 (= lambda_2)
    """
    if N <= 1:
        return 0.0, [0], 0.0

    # ---------- 1. 构造最小生成树（星形） ----------
    # edges: [(u, v), ...]
    edges = [(0, i) for i in range(1, N)]

    # ---------- 2. 构造邻接矩阵 ----------
    A = np.zeros((N, N))
    for u, v in edges:
        A[u, v] = 1
        A[v, u] = 1

    # ---------- 3. 计算度 ----------
    degrees = A.sum(axis=1).tolist()

    # ---------- 4. 拉普拉斯矩阵 ----------
    D = np.diag(degrees)
    L = D - A

    # ---------- 5. 特征值 ----------
    eigvals = np.linalg.eigvalsh(L)  # 对称矩阵，数值更稳定
    eigvals.sort()

    lambda_max = eigvals[-1]
    lambda_second_largest = eigvals[-2]  # 即 λ2

    return lambda_max, degrees, lambda_second_largest

def computeDelayMaxTree(N,D):
    best_t = OT.optimize_function_t(N,D)
    lambda_max,list_i,second_lambda = mst_laplacian_stats(N)
    #T = (D / C) * pow(10,3)  # 传输一次数据需要的时间  ms为单位
    list_max_time_air = []  # 存储每个节点的最大传输时延 考虑空中计算
    # 计算个节点的最大传输时延 考虑空中计算
    for nodeNum in list_i:
        p_i = 1 - pow((1-p),nodeNum)  # 时间不同步概率
        Q_i = 1 / (1-p_i)  # 等比数列求和
        D_t = C * H * best_t
        T_i = math.ceil(N * D/D_t)*best_t*Q_i * pow(10,3)
        #T_i = (math.ceil((N-1)/H) + 1) * Q_i * T
        list_max_time_air.append(T_i)
    tao_ij_max_air = max(list_max_time_air)

    tao_G = math.pi / (2 * lambda_max) * pow(10, 3)
    return tao_G - tao_ij_max_air + A * second_lambda, tao_ij_max_air, tao_G + A * second_lambda, tao_G, A * second_lambda, tao_G - tao_ij_max_air