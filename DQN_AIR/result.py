import find_illegal as fi
import networkx as nx
import numpy as np
from networkx.algorithms.graphical import is_valid_degree_sequence_erdos_gallai
import itertools
import math
import ComputeDelay as cd
import ComputeDelay_non_air as cdna
import matplotlib.pyplot as plt
import time
from matplotlib import rcParams
from matplotlib.font_manager import FontProperties

zh_font = FontProperties(
    fname='/System/Library/Fonts/Hiragino Sans GB.ttc',
    size=18
)

en_font = FontProperties(family='Times New Roman', size=18)
# 英文、数字
rcParams['font.family'] = 'serif'
rcParams['font.serif'] = ['Times New Roman']

# 中文
rcParams['font.sans-serif'] = ['Hiragino Sans GB']



# 字号
rcParams['font.size'] = 16

# 负号
rcParams['axes.unicode_minus'] = False

# pdf/eps
rcParams['pdf.fonttype'] = 42
rcParams['ps.fonttype'] = 42

# 刻度线朝内
rcParams['xtick.direction'] = 'in'
rcParams['ytick.direction'] = 'in'

# 上右刻度
rcParams['xtick.top'] = True
rcParams['ytick.right'] = True

# N = 5 - 10
list_aim_air = []
list_aim_none_air = []
list_air = []
list_none_air = []
KB = 1024 * 8
list_D = [32*KB, 64 * KB, 128 * KB, 256 * KB]

#list_D = [2 * KB]

list_G_delay = []


# last_reward_dict = {
#     2 * KB: [
#         811.0057, 857.5419, 920.0885, 990.8932, 1069.0081, 1150.3666, 1234.8694
#     ],
#     4 * KB: [
#         807.8522, 854.3488, 915.7776, 986.5281, 1063.4832, 1144.7723, 1228.0720
#     ],
#     8 * KB: [
#         802.5963, 846.8981, 907.1557, 976.7067, 1052.4335, 1132.4650, 1214.4773
#     ],
#     16 * KB: [
#         791.0334, 833.0613, 890.9896, 957.0638, 1030.3340, 1107.8504, 1187.2879
#     ],
# }
#
#
# list_G_DQN_Delay = [814.1593, 861.7994, 924.3995, 996.3495,1074.5329, 1157.0796, 1242.7997]

list_tao_G = []

list_secondLambda_G = []

list_time_3_32 = []
list_time_8_256 = []

def print_time_compare(list_dqn_time_3_32, list_dqn_time_8_256):
    compute_avg_time()
    plt.figure(figsize=(12, 7))  # 宽度一定要加大
    plt.boxplot([list_dqn_time_3_32, list_time_3_32, list_dqn_time_8_256, list_time_8_256],
                labels=[
                    'DQN(K=3, D=32kB)',
                    '谱图(K=3, D=32kB)',
                    'DQN(K=8, D=256kB)',
                    '谱图(K=8, D=256kB)'
                ],
                showmeans=True)
    plt.xticks(fontproperties=zh_font)
    plt.yticks(fontproperties=en_font)
    plt.ylim(-2,6)
    plt.ylabel(
        '执行时间/' + r'$\mathrm{ms}$' + '（对数化）',
        fontproperties=zh_font
    )
    plt.tight_layout()
    plt.show()
    return

def compute_avg_time():
    for i in range(50):
        t1 = time.perf_counter()
        cd.computeDelay(3, 32 * KB)
        t2 = time.perf_counter()
        list_time_3_32.append(np.log10((t2 - t1) * 1000))
        t1 = time.perf_counter()
        cd.computeDelay(8, 256 * KB)
        t2 = time.perf_counter()
        list_time_8_256.append(np.log10((t2 - t1) * 1000))

def print_compare_figure(last_reward_dict, list_G_DQN_Delay, list_tao_G_DQN, list_secondLambda_DQN_G, list_taoG_tao_max_dict, dqn_best_t):

    for i in range(3, 9):  # i是节点数,data是数据量
        list_G_delay.append(cd.computeDelay(i, 64 * 1024 * 8)[2])
        list_tao_G.append(cd.computeDelay(i, 64 * 1024 * 8)[3])
        list_secondLambda_G.append(cd.computeDelay(i, 64 * 1024 * 8)[4])

    for Data in list_D:
        list_aim_air_min_tree = []
        list_aim_air = []
        list_aim_none_air = []
        list_air = []
        list_none_air = []
        list_taoG_tao_max = []
        list_none_air_taoG_tao_max = []
        for i in range(3, 9):  # i是节点数,data是数据量
            list_aim_air_min_tree.append(cd.computeDelayMaxTree(i, Data)[0])
            list_aim_air.append(cd.computeDelay(i, Data)[0])
            list_aim_none_air.append(cdna.computeDelay_non_air(i, Data)[0])
            list_air.append(cd.computeDelay(i, Data)[1])  # 不计入拓扑进行比较
            list_none_air.append(cdna.computeDelay_non_air(i, Data)[1])
            list_taoG_tao_max.append(cd.computeDelay(i, Data)[5])
            list_none_air_taoG_tao_max.append(cdna.computeDelay_non_air(i, Data)[3])
        # 横坐标 5 到 15（必须和 list_air 长度一致）
        print(list_aim_air)
        print(list_none_air)
        x_values = np.array(range(3, 3 + len(list_air)))  # 转 numpy 数组
        plt.figure(figsize=(8, 6))
        # 绘制折线图
        plt.plot(x_values, list_aim_air, marker='o', linestyle='-', label="谱图方案")
        plt.plot(x_values, list_aim_none_air, marker='*', linestyle='-', label="无空中计算方案")
        plt.plot(x_values, last_reward_dict[Data], marker='s', linestyle='-', label="DQN方案", )  # 添加这一行
        #plt.plot(x_values, dqn_best_t[Data], marker='^', linestyle='-', label="DQN二阶段方案")
        plt.plot(x_values, list_aim_air_min_tree, marker='^', linestyle='-', label="最小生成树方案")
        # 添加标题和标签
        plt.xticks(fontproperties = zh_font)  # 横坐标刻度
        plt.yticks(fontproperties = zh_font)  # 纵坐标刻度
        plt.xlabel("节点数", fontproperties=zh_font)
        plt.ylabel("目标函数值", fontproperties=zh_font)
        #plt.ylim(-400, 700)
        plt.legend(prop=zh_font)

        plt.tight_layout()
        # 显示网格
        plt.grid(True)

        plt.figure(figsize=(8, 6))
        # 绘制折线图
        plt.plot(x_values, list_taoG_tao_max, marker='o', linestyle='-', label="谱图方案")
        plt.plot(x_values, list_none_air_taoG_tao_max, marker='*', linestyle='-', label="无空中计算方案")
        plt.plot(x_values, list_taoG_tao_max_dict[Data], marker='s', linestyle='-', label="DQN方案", )  # 添加这一行
        # 添加标题和标签
        plt.xlabel("节点数", fontproperties=zh_font)
        plt.ylabel(r'$\tau_G - \tau_{ij}^{\max}$')
        #plt.title("谱图方案, DQN方案、无空中计算方案在不同节点数下的信息一致性对比" + "   " + str(int(Data / KB)) + "KB")
        # plt.ylim(-150, 450)
        plt.legend(prop=zh_font)
        plt.xticks(fontproperties = zh_font)  # 横坐标刻度
        plt.yticks(fontproperties = zh_font)  # 纵坐标刻度
        # 显示网格
        plt.grid(True)

        plt.figure(figsize=(8, 6))
        # 绘制柱形图
        width = 0.4
        plt.bar(x_values - width / 2, list_air, width=width, label='谱图方案', color='skyblue')
        plt.bar(x_values + width / 2, list_none_air, width=width, label='无空中计算方案', color='orange')
        plt.xlabel("节点数", fontproperties=zh_font)
        plt.ylabel("传输时延/ms", fontproperties=zh_font)
        plt.xticks(fontproperties = zh_font)  # 横坐标刻度
        plt.yticks(fontproperties = zh_font)  # 纵坐标刻度
        #plt.title("谱图方案、无空中计算方案的传输时延对比" + "   " + str(int(Data / KB)) + "KB")
        plt.legend(prop=zh_font)

    x_values = np.array(range(3, 3 + len(list_air)))  # 转 numpy 数组
    plt.figure(figsize=(8, 6))
    # 绘制折线图
    plt.plot(x_values, list_G_delay, marker='o', linestyle='-', label = "谱图方案")
    plt.plot(x_values, list_G_DQN_Delay, marker='*', linestyle='-', label="DQN方案")
    plt.legend(prop=zh_font)
    plt.xlabel("节点数", fontproperties=zh_font)
    plt.ylabel(r'$\tau_G + \beta\cdot\lambda_2$')
    #plt.title("谱图方案、DQN方案在不同节点数下的(tao_G + B * second_lambda)对比")


    plt.figure(figsize=(8, 6))
    plt.plot(x_values, list_tao_G, marker='o', linestyle='-', label="谱图方案")
    plt.plot(x_values, list_tao_G_DQN, marker='*', linestyle='-', label="DQN方案")
    plt.legend(prop=zh_font)
    plt.xlabel("节点数", fontproperties=zh_font)
    plt.ylabel(r'$\tau_G$')
    #plt.title("谱图方案、DQN方案在不同节点数下的tao_G对比")


    x_values = np.array(range(3, 3 + len(list_air)))  # 转 numpy 数组
    plt.figure(figsize=(8, 6))

    # 绘制折线图
    plt.plot(x_values, list_secondLambda_G, marker='o', linestyle='-', label="谱图方案")
    plt.plot(x_values, list_secondLambda_DQN_G, marker='*', linestyle='-', label="DQN方案")
    plt.legend(prop=zh_font)
    plt.xlabel("节点数", fontproperties=zh_font)
    plt.ylabel(r'$\beta\cdot\lambda_2$')
    #plt.title("谱图方案、DQN方案在不同节点数下的(B * second_lambda)对比")
    # 显示图表
    plt.show()



def print_compare_figure2(last_reward_dict,
                         list_G_DQN_Delay,
                         list_tao_G_DQN,
                         list_secondLambda_DQN_G,
                         list_taoG_tao_max_dict,
                         dqn_best_t):

    list_G_delay.clear()
    list_tao_G.clear()
    list_secondLambda_G.clear()

    for i in range(3, 9):

        list_G_delay.append(
            cd.computeDelay(i, 64 * 1024 * 8)[2]
        )

        list_tao_G.append(
            cd.computeDelay(i, 64 * 1024 * 8)[3]
        )

        list_secondLambda_G.append(
            cd.computeDelay(i, 64 * 1024 * 8)[4]
        )

    sub_titles = ['(a)', '(b)', '(c)', '(d)']

    # ==========================================================
    # 通用绘图函数
    # ==========================================================

    def beautify_axes(ax, idx, Data):

        # 横坐标刻度固定显示 3~8
        ax.set_xticks(range(3, 9))

        # 只在最下面显示 xlabel
        if idx >= 0:
            ax.set_xlabel(
                "节点数",
                fontproperties=zh_font,
                labelpad=2
            )

        # 刻度
        ax.tick_params(
            direction='in',
            top=True,
            right=True,
            pad=3,
            length=3
        )

        # 英文字体
        for label in ax.get_xticklabels():
            label.set_fontproperties(en_font)

        for label in ax.get_yticklabels():
            label.set_fontproperties(en_font)

        # 网格
        ax.grid(
            True,
            linestyle='--',
            linewidth=0.5,
            alpha=0.6
        )

        # 分图标题
        ax.text(
            0.5,
            -0.26,
            rf'{sub_titles[idx]} $D={int(Data/KB)}\ \mathrm{{kB}}$',
            transform=ax.transAxes,
            ha='center',
            va='top',
            fontproperties=en_font
        )

    # ==========================================================
    # Figure 1 : 目标函数值
    # ==========================================================

    fig1, axes1 = plt.subplots(
        2,
        2,
        figsize=(10.0, 8.3)
    )

    axes1 = axes1.flatten()

    for idx, Data in enumerate(list_D):

        ax = axes1[idx]

        list_aim_air_min_tree = []
        list_aim_air = []
        list_aim_none_air = []

        for i in range(3, 9):

            list_aim_air_min_tree.append(
                cd.computeDelayMaxTree(i, Data)[0]
            )

            list_aim_air.append(
                cd.computeDelay(i, Data)[0]
            )

            list_aim_none_air.append(
                cdna.computeDelay_non_air(i, Data)[0]
            )

        x_values = np.array(range(3, 9))

        ax.plot(
            x_values,
            list_aim_air,
            marker='o',
            markersize=3.5,
            linewidth=1.0,
            label='谱图方案'
        )

        ax.plot(
            x_values,
            list_aim_none_air,
            marker='*',
            markersize=4.0,
            linewidth=1.0,
            label='无空中计算方案'
        )

        ax.plot(
            x_values,
            last_reward_dict[Data],
            marker='s',
            markersize=3.5,
            linewidth=1.0,
            label='DQN方案'
        )

        ax.plot(
            x_values,
            list_aim_air_min_tree,
            marker='^',
            markersize=3.5,
            linewidth=1.0,
            label='最小生成树方案'
        )

        # 只在左边显示 ylabel
        ax.set_ylabel(
                "目标函数值",
                fontproperties=zh_font,
                labelpad=2
        )

        beautify_axes(ax, idx, Data)

    handles, labels = axes1[0].get_legend_handles_labels()

    fig1.legend(
        handles,
        labels,
        loc='upper center',
        ncol=4,
        frameon=False,
        prop=zh_font,
        bbox_to_anchor=(0.5, 0.985)
    )

    fig1.subplots_adjust(
        left=0.10,
        right=0.98,
        top=0.90,
        bottom=0.15,
        wspace=0.28,
        hspace=0.48
    )

    # ==========================================================
    # Figure 2 : 信息一致性
    # ==========================================================

    fig2, axes2 = plt.subplots(
        2,
        2,
        figsize=(10.0, 8.3)
    )

    axes2 = axes2.flatten()

    for idx, Data in enumerate(list_D):

        ax = axes2[idx]

        list_taoG_tao_max = []
        list_none_air_taoG_tao_max = []

        for i in range(3, 9):

            list_taoG_tao_max.append(
                cd.computeDelay(i, Data)[5]
            )

            list_none_air_taoG_tao_max.append(
                cdna.computeDelay_non_air(i, Data)[3]
            )

        x_values = np.array(range(3, 9))

        ax.plot(
            x_values,
            list_taoG_tao_max,
            marker='o',
            markersize=3.5,
            linewidth=1.0,
            label='谱图方案'
        )

        ax.plot(
            x_values,
            list_none_air_taoG_tao_max,
            marker='*',
            markersize=4.0,
            linewidth=1.0,
            label='无空中计算方案'
        )

        ax.plot(
            x_values,
            list_taoG_tao_max_dict[Data],
            marker='s',
            markersize=3.5,
            linewidth=1.0,
            label='DQN方案'
        )


        ax.set_ylabel(
                r'$\tau_G-\tau_{ij}^{\max}$',
                labelpad=2
        )

        beautify_axes(ax, idx, Data)

    handles, labels = axes2[0].get_legend_handles_labels()

    fig2.legend(
        handles,
        labels,
        loc='upper center',
        ncol=3,
        frameon=False,
        prop=zh_font,
        bbox_to_anchor=(0.5, 0.985)
    )

    # 这里增大 hspace
    fig2.subplots_adjust(
        left=0.10,
        right=0.98,
        top=0.90,
        bottom=0.15,
        wspace=0.28,
        hspace=0.48
    )

    # ==========================================================
    # Figure 3 : 传输时延
    # ==========================================================

    fig3, axes3 = plt.subplots(
        2,
        2,
        figsize=(10.0, 8.3)
    )

    axes3 = axes3.flatten()

    for idx, Data in enumerate(list_D):

        ax = axes3[idx]

        list_air = []
        list_none_air = []

        for i in range(3, 9):

            list_air.append(
                cd.computeDelay(i, Data)[1]
            )

            list_none_air.append(
                cdna.computeDelay_non_air(i, Data)[1]
            )

        x_values = np.array(range(3, 9))

        width = 0.35

        ax.bar(
            x_values - width/2,
            list_air,
            width=width,
            label='谱图方案'
        )

        ax.bar(
            x_values + width/2,
            list_none_air,
            width=width,
            label='无空中计算方案'
        )


        ax.set_ylabel(
                "传输时延/ms",
                fontproperties=zh_font,
                labelpad=2
        )

        beautify_axes(ax, idx, Data)

    handles, labels = axes3[0].get_legend_handles_labels()

    fig3.legend(
        handles,
        labels,
        loc='upper center',
        ncol=2,
        frameon=False,
        prop=zh_font,
        bbox_to_anchor=(0.5, 0.985)
    )

    # 这里也增大 hspace
    fig3.subplots_adjust(
        left=0.10,
        right=0.98,
        top=0.90,
        bottom=0.15,
        wspace=0.28,
        hspace=0.48
    )

    plt.show()
