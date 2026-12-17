from dataclasses import dataclass

CLEARANCES = (0.4, 0.25, 0.15)


@dataclass(frozen=True)
class EnvConfig:
    clearance: float
    step: float = 0.2
    obstacle_half_width: float = 0.2
    goal: tuple[float, float] = (0.8, 0.0)
    goal_radius: float = 0.1
    start_x: float = -0.8
    max_steps: int = 25

    @property
    def obstacle_half_height(self) -> float:
        return 1.0 - self.clearance

    @property
    def corridor_y(self) -> float:
        return 1.0 - self.clearance / 2
