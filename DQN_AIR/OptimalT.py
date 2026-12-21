import numpy as np
import matplotlib.pyplot as plt



def optimize_function_t(K, D, B=10e6, SNR=10e9, t_min=0.0001, t_max=0.02):
    """
    优化函数：min { ⌈ (KD) / (B * log2(1 + S/N) * t) ⌉ * t }

    参数:
    K : int
        节点数
    D : int
        每个包的大小
    B : float
        带宽 (Hz), 默认为 10e6
    SNR : float
        信噪比，默认为 10e9
    t_min : float
        t 的最小值，默认为 0.0001
    t_max : float
        t 的最大值，默认为 0.02

    返回:
    best_t : float
        最优 t
    best_f : float
        最小 f(t)
    """

    # 计算常数 C
    C = K * D / (B * np.log2(1 + SNR))  # 不是信道容量

    # 计算可能的 k 值范围
    k_max = int(np.floor(C / t_min))
    k_min = int(np.ceil(C / t_max))

    best_t = None
    best_f = np.inf

    t_list = []
    f_list = []

    for k in range(k_min, k_max + 1):
        t_k = C / k
        if t_min <= t_k <= t_max:
            f_k = k * t_k
            t_list.append(t_k)
            f_list.append(f_k)
            if f_k < best_f:
                best_f = f_k
                best_t = t_k

    # # 绘图展示函数形状
    # t_plot = np.linspace(t_min, t_max, 1000)
    # f_plot = np.ceil(C / t_plot) * t_plot
    #
    # plt.figure(figsize=(8, 5))
    # plt.plot(t_plot, f_plot, label=r'$f(t) = \lceil C/t \rceil \cdot t$', color='blue')
    # plt.scatter(t_list, f_list, color='red', label='候选跳变点')
    # plt.axvline(best_t, color='green', linestyle='--', label=f'最优 t = {best_t:.6f}')
    # plt.xlabel('t')
    # plt.ylabel('f(t)')
    # plt.title('带向上取整的单变量优化')
    # plt.legend()
    # plt.grid(True)
    # plt.show()

    return best_t


# # 示例：调用函数并传入 K 和 D
# K = 15  # 输入的 K
# D = 512 * 1024 * 8  # 输入的 D 128KB
#
# best_t, best_f = optimize_function_t(K, D)
# print(f"最优 t: {best_t:.6f}")
# print(f"最小 f(t): {best_f:.6f}")
