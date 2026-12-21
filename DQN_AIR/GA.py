import numpy as np
import ComputeDelay as cp
import ComputeDelay_non_air as cpna

#种群大小  代数  变异概率  保留比例
def optimize(N, population_size=100, generations=100, mutation_rate=0.1, elite_frac=0.1):
    # 定义目标函数（示例，实际需替换为具体函数）
    def evaluate(solution):
        # 示例函数：假设为变量之和（实际应由问题决定）
        return cp.computeDelay(solution,N)

    # 初始化种群
    def initialize_population():
        return np.random.randint(1, N, size=(population_size, N))

    # 选择父代（锦标赛选择）
    def select_parents(pop, fitness):
        selected = []
        for _ in range(population_size):
            candidates = np.random.choice(len(pop), size=3, replace=False)
            best = candidates[np.argmax(fitness[candidates])]
            selected.append(pop[best])
        return np.array(selected)

    # 单点交叉
    def crossover(parent1, parent2):
        point = np.random.randint(1, N)
        child = np.concatenate([parent1[:point], parent2[point:]])
        return child

    # 变异
    def mutate(solution):
        for i in range(N):
            if np.random.rand() < mutation_rate:
                solution[i] = np.random.randint(1, N)
        return solution

    # 主算法流程
    population = initialize_population()
    best_solution = None
    best_fitness = -np.inf

    for gen in range(generations):
        # 计算适应度
        fitness = np.array([evaluate(ind) for ind in population])
        current_best_idx = np.argmax(fitness)
        current_best = fitness[current_best_idx]

        # 更新全局最优
        if current_best > best_fitness:
            best_fitness = current_best
            best_solution = population[current_best_idx].copy()

        # 精英保留
        elite_size = int(population_size * elite_frac)
        elite_indices = np.argsort(fitness)[-elite_size:]
        elites = population[elite_indices]

        # 选择父代
        parents = select_parents(population, fitness)

        # 生成子代
        offspring = []
        for i in range(population_size - elite_size):
            p1, p2 = parents[np.random.choice(len(parents), 2, replace=False)]
            child = crossover(p1, p2)
            child = mutate(child)
            offspring.append(child)
        offspring = np.array(offspring)

        # 组成新一代种群
        population = np.vstack([elites, offspring])

    return best_solution.tolist()


# 示例调用
# N = 7
# best_solution = optimize(N)
# print("最优解为:", best_solution)
# print("目标函数值为：",cp.computeDelay(best_solution,N))
list_result_air = []
list_result_none_air = []
list_best_solution = []
for i in range(6,11):
    best_solution = optimize(i)
    list_best_solution.append(best_solution)
    list_result_air.append((cp.computeDelay(best_solution,i)))
    list_result_none_air.append((cpna.computeDelay_non_air(best_solution,i)))
print(list_best_solution)
print(list_result_air)
print(list_result_none_air)


