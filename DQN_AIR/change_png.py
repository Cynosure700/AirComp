import matplotlib.pyplot as plt
import matplotlib.image as mpimg

# 读取现有图片
img = mpimg.imread('D:\py_project\DQN_AIR\loss_curve.png')

# 创建一个新的图形
fig, ax = plt.subplots(figsize=(10, 5))

# 显示原始图片
ax.imshow(img)

# 关闭原始坐标轴
ax.axis('off')

# 添加新标题（覆盖在原图片上方）
plt.title('DQN训练损失曲线', fontsize=15, pad=20)

# 保存修改后的图片
plt.tight_layout()
plt.savefig('D:\py_project\DQN_AIR\loss_curve_modified.png')
plt.show()

print('已生成修改标题后的图片：loss_curve_modified.png')
