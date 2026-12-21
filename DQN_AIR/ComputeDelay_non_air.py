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

A = 50
#计算每个节点的最大传输时延 不考虑空中计算
def computeDelay_non_air(N,D):
    best_t = OT.optimize_function_t(N,D)
    lambda_max, list_i, second_lamda = fds.find_min_lambda_G_and_degree(N)
    #T = (D / C) * pow(10, 3)
    list_max_time_non_air = []
    for nodeNum in list_i:
        D_t = C * H * best_t
        T_i = math.ceil((sum(list_i)*D)/D_t) * best_t * pow(10,3)
        #T_i = math.ceil(sum(list_i) / H) * T
        list_max_time_non_air.append(T_i)
    tao_ij_max_none_air = max(list_max_time_non_air)

    tao_G = (math.pi / (2 * lambda_max)) * pow(10, 3)
    return tao_G - tao_ij_max_none_air + A * second_lamda,tao_ij_max_none_air,tao_G, tao_G - tao_ij_max_none_air