##牛顿法
import math

def f(x):
    return pow(x,4)-4*pow(x,3)-6*pow(x,2)-16*x+4

def f1(x):
    return 4*pow(x,3)-12*pow(x,2)-12*x-16

def f2(x):
    return 12*pow(x,2)-24*x-12

n=0
x0 = 3
er = 1
x0_list = []
x0_list.append(x0)
while er > 0.001:
    x = x0-f1(x0)/f2(x0);
    er = abs(x0 - x)
    x0 = x
    x0_list.append(x0)
    n = n+1

#结果
print("极小值点为:",x0)
print("极小值为:",f(x0))
print("迭代次数为:",n)
print("迭代过程:",x0_list)
print("最终误差:",er)

