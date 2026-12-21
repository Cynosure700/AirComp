import math
import random as rm
import miValue as mi
import numpy as np



D = 128 * 1024 * 8 # 数据量  128KB  128 * 1024字节
B = pow(10,6) # 带宽
P_sigma = pow(10,-9) #噪声功率
P = 1  # 发射功率
C = B * math.log(1 + P/P_sigma,2) # 信道容量
H = 10  # 信道数
K = 5 # 节点数
T = (D / C) * pow(10,3)  # 传输一次数据需要的时间  ms为单位

p = 0.0124  # 基于正态分布得到的结果


list_i = [1, 1, 1, 2, 1]  # 接收与每个节点相连的节点数
#  # 先随机生成
# for i in range(K):
#      list_i.append(rm.random() * 10)

list_max_time_air = []  # 存储每个节点的最大传输时延 考虑空中计算
list_max_time_non_air = [] # 存储每个节点的最大传输时延 不考虑空中计算

# 计算个节点的最大传输时延 考虑空中计算
for nodeNum in list_i:
    p_i = 1 - pow((1-p),nodeNum)  # 时间不同步概率
    Q_i = 1 / 1-p_i  # 等比数列求和
    T_i = (math.ceil((K-1)/H) + 1) * Q_i * T
    list_max_time_air.append(T_i)

tao_ij_max_air = max(list_max_time_air)

#计算每个节点的最大传输时延 不考虑空中计算
for nodeNum in list_i:
    T_i = math.ceil(sum(list_i) / H) * T
    list_max_time_non_air.append(T_i)

tao_ij_max_non_air = max(list_max_time_non_air)

# 计算拓扑时延
G = np.full((K, K), -1)  # 非对角线元素为-1
# 给对角线元素赋值
for i in range(K):
    G[i, i] = list_i[i]   # 对角线元素复制

lambda_max = mi.power_iteration(G)
tao_G = (math.pi / (2 * lambda_max)) * pow(10,3)
print("-----单位：ms")
print("不考虑空中计算节点之间传输的最大时延：",tao_ij_max_non_air)
print("考虑空中计算节点之间传输的最大时延：",tao_ij_max_air)
print("拓扑所需的最大时延：",tao_G)
print("目标函数值为：",tao_G - tao_ij_max_air)
print("相比于无空中计算提升值：",tao_ij_max_non_air - tao_ij_max_air)