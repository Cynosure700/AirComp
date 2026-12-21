import matplotlib.pyplot as plt
import torch
from env import GraphEnv
from dqn import DQNAgent
import numpy as np
import networkx as nx
from scipy.linalg import eigvalsh
import math
import OptimalT
import find_degree_sequence
import result
import time

B = pow(10,6) # 带宽
P_sigma = pow(10,-9) #噪声功率
P = 1  # 发射功率
H = 10  # 信道数
C = (B/H) * math.log(1 + P/P_sigma,2) # 信道容量
p = 0.0124  # 基于正态分布得到的结果

def train():
    env = GraphEnv(node_num=10)
    state_dim = env.get_state().shape[0]
    action_dim = 5   # 动作维度
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agent = DQNAgent(state_dim, action_dim, device)

    episodes = 1
    max_steps = env.max_steps
    losses = []
    rewards_all = []

    for ep in range(episodes):
        state = env.reset()
        ep_reward = 0
        for step in range(max_steps):
            action = agent.select_action(state)
            next_state, reward, done, _ = env.step(action)
            agent.store_transition(state, action, reward, next_state, done)
            loss = agent.learn()
            if loss is not None:
                losses.append(loss)
            state = next_state
            ep_reward += reward
            rewards_all.append(reward)
            if done:
                break
        #rewards_all.append(ep_reward/max_steps)
        print(f"Episode {ep+1}/{episodes}, Reward: {ep_reward/max_steps:.4f}, Epsilon: {agent.epsilon:.3f}")

    # 保存模型
    torch.save(agent.net.state_dict(), "dqn_graph_model1.pth")

    # 画Loss图
    plt.figure(figsize=(10,5))
    plt.plot(losses)
    plt.xlabel("Training Steps")
    plt.ylabel("Loss")
    plt.title("DQN Training Loss")
    plt.grid()
    plt.savefig("loss_curve.png")
    plt.show()

    # 画每个Episode的平均奖励曲线
    plt.figure(figsize=(10, 5))
    plt.plot(rewards_all)
    plt.xlabel("Episode")
    plt.ylabel("Avg Reward")
    plt.title("Episode Reward Over Time")
    plt.grid()
    plt.savefig("episode_reward_curve.png")
    plt.show()

    # 返回agent和环境以便测试
    return agent, env

def test(agent, env, episodes=10):
    total_rewards = []
    for ep in range(episodes):
        state = env.reset()
        ep_reward = 0
        done = False
        while not done:
            action = agent.select_action(state)
            state, reward, done, _ = env.step(action)
            ep_reward += reward
        total_rewards.append(ep_reward)
        print(f"Test Episode {ep+1}, Reward: {ep_reward:.4f}")
    avg_reward = sum(total_rewards)/episodes
    print(f"Average Test Reward: {avg_reward:.4f}")



KB = 1024 * 8



last_reward_dict = {
    64 * KB: [],
    128 * KB: [],
    256 * KB: [],
    32 * KB: [],
}

dqn_best_t = {
    64 * KB: [],
    128 * KB: [],
    256 * KB: [],
    32 * KB: [],
}

list_G_DQN_Delay_dict = {
    64 * KB: [],
    128 * KB: [],
    256 * KB: [],
    32 * KB: [],
}

list_G_DQN_Delay = []


list_tao_G_dict = {
    64 * KB: [],
    128 * KB: [],
    256 * KB: [],
    32 * KB: [],
}

list_tao_G = []

list_secondLambda_G_dict = {
    64 * KB: [],
    128 * KB: [],
    256 * KB: [],
    32 * KB: [],
}

list_secondLambda_G = []

list_tao_G_tao_max_dict = {
    64 * KB: [],
    128 * KB: [],
    256 * KB: [],
    32 * KB: [],
}


A = 50
list_time_avg_3_32 = []

list_time_avg_8_256 = []



def test_different_node_nums(agent, node_nums, episodes=1,target_state_dim=101):   # 再补数据量不同的即可
    KB = 1024 * 8
    list_D = [32*KB, 64 * KB, 128 * KB, 256 * KB]
    for n in node_nums:
        for Data in list_D:
            env = GraphEnv(node_num=n, D = Data)  # 根据不同节点数新建环境
            total_rewards = []
            last_reward = 0
            for ep in range(episodes):
                state = env.test_reset()
                state = pad_state(state, target_state_dim)  # 补零
                ep_reward = 0
                done = False
                while not done:
                    action = agent.select_action(state)
                    next_state, reward, done, _ = env.step(action)
                    next_state = pad_state(next_state, target_state_dim)  # 补零
                    state = next_state
                    ep_reward += reward
                    last_reward = reward
                total_rewards.append(ep_reward)
            list_i = [d for _, d in sorted(env.G.degree())]
            #print(env.G)
            #print(list_i)
            # #print(nx.is_connected(env.G))
            max_lambda, second_lambda = find_degree_sequence.compute_max_eigen(env.G)
            tao_G = math.pi / (2 * max_lambda) * pow(10, 3)
            G_info = math.pi / (2 * max_lambda) * pow(10, 3) + A * second_lambda
            best_t = OptimalT.optimize_function_t(n, Data)
            list_max_time_air = []  # 存储每个节点的最大传输时延 考虑空中计算
            # 计算个节点的最大传输时延 考虑空中计算
            for nodeNum in list_i:
                p_i = 1 - pow((1 - p), nodeNum)  # 时间不同步概率
                Q_i = 1 / (1 - p_i)  # 等比数列求和
                D_t = C * H * best_t
                T_i = math.ceil(n * Data / D_t) * best_t * Q_i * pow(10, 3)
                # T_i = (math.ceil((N-1)/H) + 1) * Q_i * T
                list_max_time_air.append(T_i)
            tao_ij_max_air = max(list_max_time_air)
            dqnBestT = DQN_bestT(n, Data, max_lambda, second_lambda, best_t, list_i)
            dqn_best_t[Data].append(dqnBestT)
            #print(tao_G)
            avg_reward = sum(total_rewards) / episodes
            #print(f"Node num: {n}, Data: {Data/KB} KB , Last Reward: {last_reward:.4f}, ")
            last_reward_dict[Data].append(last_reward)
            #print(f"Node num: {n}, Data: {Data/KB} KB , DQN BestT: {dqnBestT:.4f}, ")
            #print(f"Node num: {n}, Data: {Data/KB} KB , tao_G + A * second_lambda: {G_info:.4f}, ")

            #print(f"Node num: {n}, Data: {Data / KB} KB , tao_G - tao_ij_max_air: {tao_G - tao_ij_max_air:.4f}, ")
            list_G_DQN_Delay_dict[Data].append(G_info)
            list_tao_G_dict[Data].append(tao_G)
            list_secondLambda_G_dict[Data].append(A * second_lambda)
            list_tao_G_tao_max_dict[Data].append(tao_G - tao_ij_max_air)



def test_different_node_nums_time(agent, node_nums, episodes=1,target_state_dim=101):   # 再补数据量不同的即可
    KB = 1024 * 8
    for k in range(50):
        t1 = time.time()
        n = 3
        Data = 32 * KB
        env = GraphEnv(node_num=n, D=Data)  # 根据不同节点数新建环境
        total_rewards = []
        last_reward = 0
        for ep in range(episodes):
            state = env.test_reset()
            state = pad_state(state, target_state_dim)  # 补零
            ep_reward = 0
            done = False
            while not done:
                action = agent.select_action(state)
                next_state, reward, done, _ = env.step(action)
                next_state = pad_state(next_state, target_state_dim)  # 补零
                state = next_state
                ep_reward += reward
                last_reward = reward
            total_rewards.append(ep_reward)
        # list_i = [d for _, d in sorted(env.G.degree())]
        # print(env.G)
        # print(list_i)
        # #print(nx.is_connected(env.G))
        # max_lambda, second_lambda = find_degree_sequence.compute_max_eigen(env.G)
        # tao_G = math.pi / (2 * max_lambda) * pow(10, 3)
        # G_info = math.pi / (2 * max_lambda) * pow(10, 3) + A * second_lambda
        best_t = OptimalT.optimize_function_t(n, Data)
        list_max_time_air = []  # 存储每个节点的最大传输时延 考虑空中计算
        # 计算个节点的最大传输时延 考虑空中计算
        # for nodeNum in list_i:
        #     p_i = 1 - pow((1 - p), nodeNum)  # 时间不同步概率
        #     Q_i = 1 / (1 - p_i)  # 等比数列求和
        #     D_t = C * H * best_t
        #     T_i = math.ceil(n * Data / D_t) * best_t * Q_i * pow(10, 3)
        #     # T_i = (math.ceil((N-1)/H) + 1) * Q_i * T
        #     list_max_time_air.append(T_i)
        # tao_ij_max_air = max(list_max_time_air)
        # dqnBestT = DQN_bestT(n, Data, max_lambda, second_lambda, best_t, list_i)


    # print(tao_G)
    # avg_reward = sum(total_rewards) / episodes
    # print(f"Node num: {n}, Data: {Data/KB} KB , Last Reward: {last_reward:.4f}, ")
    # last_reward_dict[Data].append(last_reward)
    # print(f"Node num: {n}, Data: {Data/KB} KB , DQN BestT: {dqnBestT:.4f}, ")
    # print(f"Node num: {n}, Data: {Data/KB} KB , tao_G + A * second_lambda: {G_info:.4f}, ")

    # print(f"Node num: {n}, Data: {Data / KB} KB , tao_G - tao_ij_max_air: {tao_G - tao_ij_max_air:.4f}, ")
    # list_G_DQN_Delay_dict[Data].append(G_info)
    # list_tao_G_dict[Data].append(tao_G)
    # list_secondLambda_G_dict[Data].append(A * second_lambda)
    # list_tao_G_tao_max_dict[Data].append(tao_G - tao_ij_max_air)
        t2 = time.time()
        list_time_avg_3_32.append(np.log10((t2 - t1) * 1000))

    for k in range(50):
        t1 = time.time()
        n = 8
        Data = 256 * KB
        env = GraphEnv(node_num=n, D=Data)  # 根据不同节点数新建环境
        total_rewards = []
        last_reward = 0
        for ep in range(episodes):
            state = env.test_reset()
            state = pad_state(state, target_state_dim)  # 补零
            ep_reward = 0
            done = False
            while not done:
                action = agent.select_action(state)
                next_state, reward, done, _ = env.step(action)
                next_state = pad_state(next_state, target_state_dim)  # 补零
                state = next_state
                ep_reward += reward
                last_reward = reward
            total_rewards.append(ep_reward)
        # list_i = [d for _, d in sorted(env.G.degree())]
        # print(env.G)
        # print(list_i)
        # #print(nx.is_connected(env.G))
        # max_lambda, second_lambda = find_degree_sequence.compute_max_eigen(env.G)
        # tao_G = math.pi / (2 * max_lambda) * pow(10, 3)
        # G_info = math.pi / (2 * max_lambda) * pow(10, 3) + A * second_lambda
        best_t = OptimalT.optimize_function_t(n, Data)
        list_max_time_air = []  # 存储每个节点的最大传输时延 考虑空中计算
        # 计算个节点的最大传输时延 考虑空中计算
        # for nodeNum in list_i:
        #     p_i = 1 - pow((1 - p), nodeNum)  # 时间不同步概率
        #     Q_i = 1 / (1 - p_i)  # 等比数列求和
        #     D_t = C * H * best_t
        #     T_i = math.ceil(n * Data / D_t) * best_t * Q_i * pow(10, 3)
        #     # T_i = (math.ceil((N-1)/H) + 1) * Q_i * T
        #     list_max_time_air.append(T_i)
        # tao_ij_max_air = max(list_max_time_air)
        # dqnBestT = DQN_bestT(n, Data, max_lambda, second_lambda, best_t, list_i)

        # print(tao_G)
        # avg_reward = sum(total_rewards) / episodes
        # print(f"Node num: {n}, Data: {Data/KB} KB , Last Reward: {last_reward:.4f}, ")
        # last_reward_dict[Data].append(last_reward)
        # print(f"Node num: {n}, Data: {Data/KB} KB , DQN BestT: {dqnBestT:.4f}, ")
        # print(f"Node num: {n}, Data: {Data/KB} KB , tao_G + A * second_lambda: {G_info:.4f}, ")

        # print(f"Node num: {n}, Data: {Data / KB} KB , tao_G - tao_ij_max_air: {tao_G - tao_ij_max_air:.4f}, ")
        # list_G_DQN_Delay_dict[Data].append(G_info)
        # list_tao_G_dict[Data].append(tao_G)
        # list_secondLambda_G_dict[Data].append(A * second_lambda)
        # list_tao_G_tao_max_dict[Data].append(tao_G - tao_ij_max_air)
        t2 = time.time()
        list_time_avg_8_256.append(np.log10((t2 - t1) * 1000))


def DQN_bestT(N, D, max_lambda, second_lambda, best_t, list_i):
    p = 0.0124
    A = 50
    B = pow(10, 6)  # 带宽
    P_sigma = pow(10, -9)  # 噪声功率
    P = 1  # 发射功率
    H = 10  # 信道数
    C = (B / H) * math.log(1 + P / P_sigma, 2)  # 信道容量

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

    tao_G = math.pi / (2 * max_lambda) * pow(10, 3)

    return tao_G - tao_ij_max_air + A * second_lambda

# 补零函数，用来测试不同的节点数
def pad_state(state, target_length=101):
    state = np.array(state)
    if state.shape[0] < target_length:
        # 补零到目标长度
        padding = np.zeros(target_length - state.shape[0])
        padded_state = np.concatenate([state, padding])
    else:
        # 如果超过长度，截断（根据需求可选择不截断）
        padded_state = state[:target_length]
    return padded_state

if __name__ == "__main__":
    # agent, env = train()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agent = DQNAgent(state_dim=101, action_dim=5, device=device)
    agent.net.load_state_dict(torch.load('dqn_graph_model1.pth', map_location=device))
    agent.net.eval()  # 设置为评估模式（不启用 Dropout、BatchNorm）
    agent.epsilon = 0  # 强制贪婪选择，禁用探索
    node_nums = range(3, 9)  # 节点数3到8
    test_different_node_nums(agent, node_nums)
    test_different_node_nums_time(agent, node_nums)
    list_G_DQN_Delay = list_G_DQN_Delay_dict[64 * 1024 * 8]
    list_secondLambda_G = list_secondLambda_G_dict[64 * 1024 * 8]
    list_tao_G = list_tao_G_dict[64 * 1024 * 8]
    #print(last_reward_dict)
    #print(list_G_DQN_Delay)
    result.print_compare_figure2(last_reward_dict, list_G_DQN_Delay, list_tao_G, list_secondLambda_G, list_tao_G_tao_max_dict, dqn_best_t)
    #test(agent, env)
    #result.print_time_compare(list_time_avg_3_32, list_time_avg_8_256)
