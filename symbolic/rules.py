from environment.physics import Config


def clamp_paddle(lo: float, hi: float, y: float) -> float:
    return max(lo, min(hi, y))


def safe_target(predicted_y: float, cfg: Config) -> float:
    half = cfg.paddle_height / 2
    return clamp_paddle(half, cfg.height - half, predicted_y)


def can_reach(paddle_y: float, target_y: float, ticks: float, cfg: Config) -> bool:
    return abs(target_y - paddle_y) <= cfg.paddle_speed * ticks