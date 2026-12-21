import ComputeDelay as cd
import ComputeDelay_non_air as cdna
import matplotlib.pyplot as plt
import time
from matplotlib import rcParams
from matplotlib.font_manager import FontProperties

zh_font = FontProperties(
    fname='/System/Library/Fonts/Hiragino Sans GB.ttc',
    size=16
)

en_font = FontProperties(family='Times New Roman', size=16)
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

# 横坐标：数据量（单位 KB）
x_values = [32, 64, 128, 256]

# 对应的三个系列数据
air_values = [14, 10, 8, 4]
dqn_values = [30, 19, 10, 6]
none_air_values = [6, 5, 4, 3]

# 创建图形
plt.figure(figsize=(8, 6))

# 绘制三条线
plt.plot(x_values, air_values, marker='o', linestyle='-', label="谱图方案")
plt.plot(x_values, none_air_values, marker='*', linestyle='-', label="无空中计算方案")
plt.plot(x_values, dqn_values, marker='s', linestyle='-', label="DQN方案")

# 设置标签和标题
plt.xlabel("数据量/KB", fontproperties=zh_font)
plt.ylabel("集群最大节点数", fontproperties=zh_font)
#plt.title("谱图方案, DQN方案、无空中计算方案在不同数据量下的集群最大节点数对比")
plt.xticks(fontproperties=zh_font)  # 横坐标刻度
plt.yticks(fontproperties=zh_font)  # 纵坐标刻度
# 显示图例、网格
plt.legend(prop=zh_font)
plt.grid(True)

# 展示图像
plt.show()
