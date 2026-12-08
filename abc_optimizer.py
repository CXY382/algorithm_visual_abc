"""面向连续函数最小化的人工蜂群算法（Artificial Bee Colony, ABC）。

算法核心使用 Python 标准库；运行内置绘图示例还需要安装 matplotlib。示例会用 ABC 搜索二维 Rastrigin 函数的最小值。
"""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, inf, isfinite, pi
from random import Random
from typing import Callable, Sequence


# 目标函数接收一个实数向量，返回需要最小化的实数值。
Objective = Callable[[Sequence[float]], float]


@dataclass
class FoodSource:
    """一个蜜源就是一个候选解。

    position: 候选解的坐标，例如 [x1, x2]
    value:    目标函数值，越小越好
    trials:   连续未能改进该蜜源的次数
    """

    position: list[float]
    value: float
    trials: int = 0


@dataclass
class ABCResult:
    """算法运行结果及便于分析的统计信息。"""

    best_position: list[float]
    best_value: float
    history: list[float]
    best_positions_history: list[list[float]]
    evaluations: int
    scouts_sent: int


class ArtificialBeeColony:
    """连续变量、单目标最小化问题的标准人工蜂群算法。

    每轮算法依次执行：
      1. 雇佣蜂阶段：每个蜜源尝试产生一个邻域候选解。
      2. 观察蜂阶段：按蜜源适应度概率选择蜜源，并继续尝试改进。
      3. 侦察蜂阶段：长期未改善的蜜源被随机新解替换。

    参数
    ----
    objective:
        目标函数。输入长度为维数的 list[float]，返回要最小化的数值。
    bounds:
        每一维的 (下界, 上界)，例如 [(-5.12, 5.12), (-5.12, 5.12)]。
    colony_size:
        蜜源数量。标准 ABC 中雇佣蜂数量与蜜源数量相同。
    limit:
        蜜源连续未改善多少次后，侦察蜂才放弃并重新初始化它。
    max_cycles:
        算法最多运行的循环数。
    onlooker_count:
        观察蜂数量；省略时设为蜜源数量。
    seed:
        随机种子。提供整数可复现实验；设为 None 时使用随机种子。
    """

    def __init__(
        self,
        objective: Objective,
        bounds: Sequence[tuple[float, float]],
        colony_size: int = 20,
        limit: int = 40,
        max_cycles: int = 300,
        onlooker_count: int | None = None,
        seed: int | None = None,
    ) -> None:
        if not bounds:
            raise ValueError("bounds 至少要包含一个维度。")
        if colony_size < 2:
            raise ValueError("colony_size 至少为 2，邻域搜索需要两个不同蜜源。")
        if limit < 1:
            raise ValueError("limit 必须大于或等于 1。")
        if max_cycles < 1:
            raise ValueError("max_cycles 必须大于或等于 1。")

        # 统一转为浮点数，并验证每维搜索区间有效。
        self.bounds = [(float(low), float(high)) for low, high in bounds]
        for dimension, (low, high) in enumerate(self.bounds):
            if not isfinite(low) or not isfinite(high) or low >= high:
                raise ValueError(
                    f"第 {dimension} 维边界无效：要求有限数值且下界小于上界。"
                )

        self.objective = objective
        self.dimension = len(self.bounds)
        self.colony_size = colony_size
        self.onlooker_count = onlooker_count or colony_size
        self.limit = limit
        self.max_cycles = max_cycles
        self.rng = Random(seed)

        # evaluations 在每次真正计算目标函数时递增。
        self.evaluations = 0
        self.scouts_sent = 0

    def _evaluate(self, position: Sequence[float]) -> float:
        """计算目标函数值，并把 NaN/无穷大视作不可用解。"""
        self.evaluations += 1
        value = float(self.objective(position))
        return value if isfinite(value) else inf

    def _random_position(self) -> list[float]:
        """在每一维的边界内均匀随机生成一个新蜜源。"""
        return [self.rng.uniform(low, high) for low, high in self.bounds]

    def _fitness(self, value: float) -> float:
        """把“越小越好”的目标值转换为“越大越好”的适应度。

        采用 ABC 常用的分段变换：
          f >= 0: fitness = 1 / (1 + f)
          f <  0: fitness = 1 + |f|

        因此，较小的目标函数值对应较大的适应度和更高的被选概率。
        """
        if not isfinite(value):
            return 1e-300
        if value >= 0:
            return 1.0 / (1.0 + value)
        return 1.0 + abs(value)

    def _selection_probabilities(self, foods: Sequence[FoodSource]) -> list[float]:
        """按适应度归一化，得到观察蜂选择各蜜源的轮盘概率。"""
        fitnesses = [self._fitness(food.value) for food in foods]
        total = sum(fitnesses)

        # 正常情况下 total 大于 0；保留均匀概率作为极端情况的保护。
        if not isfinite(total) or total <= 0:
            return [1.0 / len(foods)] * len(foods)
        return [fitness / total for fitness in fitnesses]

    def _roulette_wheel(self, probabilities: Sequence[float]) -> int:
        """按给定概率抽取蜜源索引（轮盘赌选择）。"""
        marker = self.rng.random()
        cumulative = 0.0
        for index, probability in enumerate(probabilities):
            cumulative += probability
            if marker <= cumulative:
                return index
        # 处理浮点数累计误差：落到最后一个蜜源。
        return len(probabilities) - 1

    def _neighbor_candidate(self, foods: Sequence[FoodSource], source_index: int) -> list[float]:
        """围绕一个蜜源产生邻域候选解。

        先随机选择另一个蜜源 k，再随机选择一个坐标 j，按照

            v_j = x_ij + phi * (x_ij - x_kj),   phi ∈ [-1, 1]

        更新这一维。其它坐标保持不变。最后把新坐标裁剪回合法边界。
        """
        # 随机挑选一个与当前蜜源不同的参照蜜源。
        other_index = self.rng.randrange(self.colony_size - 1)
        if other_index >= source_index:
            other_index += 1

        # 标准 ABC 每次邻域试探随机改动一个维度。
        dimension_index = self.rng.randrange(self.dimension)
        phi = self.rng.uniform(-1.0, 1.0)

        candidate = foods[source_index].position.copy()
        current_value = foods[source_index].position[dimension_index]
        other_value = foods[other_index].position[dimension_index]
        candidate_value = current_value + phi * (current_value - other_value)

        # 越界时裁剪至边界，保证目标函数只会收到有效范围内的候选解。
        low, high = self.bounds[dimension_index]
        candidate[dimension_index] = min(high, max(low, candidate_value))
        return candidate

    def _try_improvement(self, foods: list[FoodSource], source_index: int) -> None:
        """对一个蜜源执行一次试探，并按贪心策略接受或拒绝候选解。"""
        source = foods[source_index]
        candidate_position = self._neighbor_candidate(foods, source_index)
        candidate_value = self._evaluate(candidate_position)

        # 最小化问题：新解更小时才接受。
        if candidate_value < source.value:
            source.position = candidate_position
            source.value = candidate_value
            source.trials = 0  # 改善后，未改善计数清零。
        else:
            source.trials += 1  # 未改善，累计一次失败尝试。

    def _initialize_sources(self) -> list[FoodSource]:
        """随机初始化全部蜜源，并计算它们的目标函数值。"""
        foods: list[FoodSource] = []
        for _ in range(self.colony_size):
            position = self._random_position()
            foods.append(FoodSource(position, self._evaluate(position)))
        return foods

    def optimize(self) -> ABCResult:
        """运行 ABC，返回历史最优解、收敛记录与运行统计。"""
        # 每次调用 optimize 都从头开始，避免多次调用时混用旧统计量。
        self.evaluations = 0
        self.scouts_sent = 0
        foods = self._initialize_sources()

        # global_best 始终保存迄今发现的最好位置和值；复制坐标，避免后续原地变化。
        best_food = min(foods, key=lambda food: food.value)
        global_best_position = best_food.position.copy()
        global_best_value = best_food.value
        history = [global_best_value]  # history[0] 是初始化后的最优值。
        # 保存每轮结束时的全局最优坐标，用于绘制搜索轨迹。
        best_positions_history = [global_best_position.copy()]

        for _cycle in range(1, self.max_cycles + 1):
            # ── 阶段一：雇佣蜂 ─────────────────────────────────────
            # 每只雇佣蜂负责一个蜜源，各试探一次邻域解。
            for source_index in range(self.colony_size):
                self._try_improvement(foods, source_index)

            # ── 阶段二：观察蜂 ─────────────────────────────────────
            # 计算蜜源被选中的概率。好蜜源概率更高，但所有有限适应度蜜源
            # 都保留非零被选机会。每只观察蜂独立进行一次轮盘抽样。
            probabilities = self._selection_probabilities(foods)
            for _ in range(self.onlooker_count):
                source_index = self._roulette_wheel(probabilities)
                self._try_improvement(foods, source_index)

            # ── 阶段三：侦察蜂 ─────────────────────────────────────
            # 达到 limit 的蜜源被认为停滞，放弃旧位置并随机寻找新蜜源。
            for food in foods:
                if food.trials >= self.limit:
                    food.position = self._random_position()
                    food.value = self._evaluate(food.position)
                    food.trials = 0
                    self.scouts_sent += 1

            # 更新历史最优解。即使当前蜜源后来被侦察蜂替换，历史最优仍保留。
            cycle_best = min(foods, key=lambda food: food.value)
            if cycle_best.value < global_best_value:
                global_best_position = cycle_best.position.copy()
                global_best_value = cycle_best.value

            history.append(global_best_value)
            best_positions_history.append(global_best_position.copy())

        return ABCResult(
            best_position=global_best_position,
            best_value=global_best_value,
            history=history,
            best_positions_history=best_positions_history,
            evaluations=self.evaluations,
            scouts_sent=self.scouts_sent,
        )


def plot_result(
    result: ABCResult,
    objective: Objective,
    bounds: Sequence[tuple[float, float]],
    save_path: str = "abc_result.png",
) -> None:
    """绘制二维目标函数上的最优解轨迹和收敛曲线。

    需要安装 matplotlib：python -m pip install matplotlib
    左图是目标函数等高线与“每轮历史最优点”的轨迹；右图是历史最优值。
    这条轨迹记录的是全局最优解的位置，不是每只蜂的完整移动轨迹。
    """
    if len(bounds) != 2:
        raise ValueError("结果图目前只支持二维目标函数。")

    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise ImportError(
            "绘图需要 matplotlib。请先运行：python -m pip install matplotlib"
        ) from error

    # 均匀采样二维搜索范围，计算每个网格位置的目标函数值。
    # 这里用纯 Python 列表，网格数量为 100×100，适合作为课程演示。
    grid_size = 100
    (x_low, x_high), (y_low, y_high) = bounds
    x_values = [x_low + (x_high - x_low) * i / (grid_size - 1) for i in range(grid_size)]
    y_values = [y_low + (y_high - y_low) * i / (grid_size - 1) for i in range(grid_size)]
    z_values = [
        [objective([x, y]) for x in x_values]
        for y in y_values
    ]

    # 使用并排子图：左边解释“往哪里找”，右边解释“解有没有变好”。
    figure, (surface_axis, convergence_axis) = plt.subplots(
        1, 2, figsize=(13, 5.2), constrained_layout=True
    )

    contours = surface_axis.contourf(
        x_values, y_values, z_values, levels=35, cmap="viridis"
    )
    figure.colorbar(contours, ax=surface_axis, label="目标函数值 f(x)")

    path_x = [position[0] for position in result.best_positions_history]
    path_y = [position[1] for position in result.best_positions_history]
    surface_axis.plot(path_x, path_y, color="white", linewidth=1.3, alpha=0.9)
    surface_axis.scatter(
        path_x[0], path_y[0], color="#f4c542", edgecolor="black",
        s=65, label="初始全局最优", zorder=3
    )
    surface_axis.scatter(
        path_x[-1], path_y[-1], color="#ff5b5b", edgecolor="white",
        marker="*", s=180, label="最终最优解", zorder=4
    )
    surface_axis.set_title("全局最优位置搜索轨迹")
    surface_axis.set_xlabel("x₁")
    surface_axis.set_ylabel("x₂")
    surface_axis.legend(loc="best")

    convergence_axis.plot(range(len(result.history)), result.history, color="#167b63")
    convergence_axis.set_title("ABC 收敛曲线")
    convergence_axis.set_xlabel("循环次数")
    convergence_axis.set_ylabel("历史最优函数值")
    convergence_axis.grid(True, alpha=0.25)

    figure.suptitle(f"人工蜂群算法结果（最优值 = {result.best_value:.6g}）")
    figure.savefig(save_path, dpi=160, bbox_inches="tight")
    print(f"结果图已保存到: {save_path}")
    plt.show()


def rastrigin(position: Sequence[float]) -> float:
    """Rastrigin 函数：多峰测试函数，二维全局最小值为 f(0, 0) = 0。"""
    dimension = len(position)
    return 10.0 * dimension + sum(
        value**2 - 10.0 * cos(2.0 * pi * value) for value in position
    )


if __name__ == "__main__":
    # 两个坐标的搜索范围均为 [-5.12, 5.12]。
    optimizer = ArtificialBeeColony(
        objective=rastrigin,
        bounds=[(-5.12, 5.12), (-5.12, 5.12)],
        colony_size=24,
        onlooker_count=24,
        limit=30,
        max_cycles=300,
        seed=2026,  # 固定随机种子，便于复现实验；改为 None 可使用随机种子。
    )

    result = optimizer.optimize()

    print("ABC 搜索完成")
    print(f"最优坐标: ({result.best_position[0]:.6f}, {result.best_position[1]:.6f})")
    print(f"最优函数值: {result.best_value:.10f}")
    print(f"函数评估次数: {result.evaluations}")
    print(f"侦察蜂重启次数: {result.scouts_sent}")
    print(f"记录的收敛点数: {len(result.history)}")

    # 运行后弹出结果图，同时在当前目录保存 abc_result.png。
    plot_result(
        result=result,
        objective=rastrigin,
        bounds=[(-5.12, 5.12), (-5.12, 5.12)],
        save_path="abc_result.png",
    )

