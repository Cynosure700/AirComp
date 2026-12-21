import numpy as np
import networkx as nx
import math

B = pow(10,6) # 带宽
P_sigma = pow(10,-9) #噪声功率
P = 1  # 发射功率
H = 10  # 信道数
C = (B/H) * math.log(1 + P/P_sigma,2) # 信道容量
#T = (D / C) * pow(10,3)  # 传输一次数据需要的时间  ms为单位
KB = 1024 * 8
list_D = [4 * KB, 8 * KB, 16 * KB, 32 * KB, 64 * KB]

A = 50

p = 0.0124  # 基于正态分布得到的结果

class GraphEnv:
    def __init__(self, node_num=10, D = 32 * KB):
        self.node_num = node_num
        self.T_min = 0.0001
        self.T_max = 0.02
        self.max_steps = 5000
        self.D = D
        self.reset()  # 训练时需要去掉test，其实应该无所谓

    def reset(self):
        # 初始化为随机树，保证连通
        self.G = nx.random_tree(self.node_num)
        # 初始化时隙持续时间为0.001s
        self.T = 0.001
        self.steps = 0
        return self.get_state()

    def test_reset(self):
        # 生成固定的连通图
        self.G = nx.cycle_graph(self.node_num)
        # 初始化时隙持续时间为0.001s
        self.T = 0.001
        self.steps = 0
        return self.get_state()

    def get_state(self):
        """
        将图和时隙时间编码成状态向量
        这里使用简单的邻接矩阵展开 + 时隙时间向量拼接
        """
        adj = nx.to_numpy_array(self.G)  # (node_num, node_num)
        adj_flat = adj.flatten()          # 图展平为一维
        state = np.concatenate([adj_flat, [self.T]])
        return state.astype(np.float32)

    def _clip_time_slots(self):  # 对T进行裁剪
        self.T = np.clip(self.T, self.T_min, self.T_max)

    def _is_connected_after_removal(self, u, v):
        """
        检查删除边(u,v)后图是否连通
        """
        self.G.remove_edge(u, v)
        connected = nx.is_connected(self.G)
        self.G.add_edge(u, v)
        return connected

    def step(self, action):
        """
        执行动作，返回 (next_state, reward, done, info)
        动作编号：
        0 - 删除度最大节点中，与它相连的度最大的邻居的边（保持连通）
        1 - 在度最小和次小的节点间添加边（依次尝试）
        2 - 所有时隙时间乘0.9，剪裁下限
        3 - 所有时隙时间乘1.1，剪裁上限
        4 - 什么都不做
        """
        done = False
        info = {}

        if action == 0:
            # 找度最大节点u
            degrees = dict(self.G.degree())
            u = max(degrees, key=degrees.get)

            # u的邻居按度降序
            neighbors = list(self.G.neighbors(u))
            neighbors_degrees = [(v, degrees[v]) for v in neighbors]
            neighbors_degrees.sort(key=lambda x: x[1], reverse=True)

            # 尝试删除边(u, v_i)，保持连通
            removed = False
            for v, _ in neighbors_degrees:
                if self._is_connected_after_removal(u, v):
                    self.G.remove_edge(u, v)
                    removed = True
                    break
            # 如果都删不了，图保持不变

        elif action == 1:
            # 计算所有节点度并排序
            degrees = dict(self.G.degree())
            nodes_sorted = sorted(degrees.items(), key=lambda x: x[1])  # 升序

            # 依次尝试在度最小节点和度第二小、第三小...之间添加边
            added = False
            u = nodes_sorted[0][0]
            for i in range(1, len(nodes_sorted)):
                v = nodes_sorted[i][0]
                if not self.G.has_edge(u, v):
                    self.G.add_edge(u, v)
                    added = True
                    break
            # 若全部有边，图保持不变

        elif action == 2:
            # 所有时隙时间乘0.9，剪裁下限
            self.T *= 0.9
            self._clip_time_slots()

        elif action == 3:
            # 所有时隙时间乘1.1，剪裁上限
            self.T *= 1.1
            self._clip_time_slots()

        elif action == 4:
            pass

        else:
            raise ValueError("Invalid action")

        self.steps += 1
        if self.steps >= self.max_steps:
            done = True

        reward = self.compute_reward()
        next_state = self.get_state()

        return next_state, reward, done, info

    def compute_reward(self):
        """
        奖励 = 最大谱半径 - 通信时延总和 + B * second_lambda
        """
        L = nx.laplacian_matrix(self.G).toarray()
        N = len(self.G.nodes)
        # 计算特征值，并按从小到大排序
        eigenvalues = np.linalg.eigvalsh(L)  # eigvalsh 更快更稳定（适用于对称矩阵）
        max_lambda = eigenvalues[-1]  # 最大特征值（谱半径）
        second_lambda = eigenvalues[1]  # 第二小特征值（代数连通度）
        tao_G = math.pi / (2 * max_lambda) * pow(10, 3)
        list_i = [d for _, d in sorted(self.G.degree())]
        list_max_time_air = []  # 存储每个节点的最大传输时延 考虑空中计算
        # 计算个节点的最大传输时延 考虑空中计算
        for nodeNum in list_i:
            p_i = 1 - pow((1 - p), nodeNum)  # 时间不同步概率
            Q_i = 1 / (1 - p_i)  # 等比数列求和
            D_t = C * H * self.T
            T_i = math.ceil(N * self.D / D_t) * self.T * Q_i * pow(10, 3)
            # T_i = (math.ceil((N-1)/H) + 1) * Q_i * T
            list_max_time_air.append(T_i)
        tao_ij_max_air = max(list_max_time_air)


        reward = tao_G - tao_ij_max_air + A * second_lambda
        return reward
