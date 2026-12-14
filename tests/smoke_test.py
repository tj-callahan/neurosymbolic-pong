"""Headless smoke test: no window, no pytest needed.

Run from the project root:

    python -m tests.smoke_test

It also works under pytest (``python -m pytest tests``) if you install it later.
"""

from __future__ import annotations

import os

import numpy as np

from environment.controllers import ball_follower, idle
from environment.physics import Action, Config, GameState, Side, new_game, step

CFG = Config()


def simulate(seed: int, ticks: int, left=ball_follower, right=ball_follower) -> tuple[GameState, dict]:
    rng = np.random.default_rng(seed)
    state = new_game(CFG, rng)
    counts = {"hits": 0, "walls": 0, "points": 0}
    for _ in range(ticks):
        state, ev = step(state, left(state, CFG, Side.LEFT), right(state, CFG, Side.RIGHT), CFG, rng)
        counts["hits"] += ev.hit is not None
        counts["walls"] += ev.wall_bounce
        counts["points"] += ev.scored is not None
        # Invariants that must hold on every tick
        assert CFG.ball_radius <= state.ball_y <= CFG.height - CFG.ball_radius, state
        for y in (state.left_y, state.right_y):
            assert CFG.paddle_height / 2 <= y <= CFG.height - CFG.paddle_height / 2, state
        speed = float(np.hypot(state.ball_vx, state.ball_vy))
        assert speed <= CFG.max_ball_speed + 1e-9, speed
    return state, counts


def test_deterministic_with_seed() -> None:
    a, _ = simulate(seed=42, ticks=5_000)
    b, _ = simulate(seed=42, ticks=5_000)
    assert a == b


def test_long_rally_respects_invariants() -> None:
    _, counts = simulate(seed=0, ticks=20_000)
    assert counts["hits"] > 0 and counts["walls"] > 0


def test_idle_players_concede_points() -> None:
    state, counts = simulate(seed=1, ticks=5_000, left=idle, right=idle)
    assert counts["points"] > 0
    assert state.score_left + state.score_right == counts["points"]


def test_center_hit_returns_ball_straight() -> None:
    cfg = CFG
    rng = np.random.default_rng(0)
    # Ball just right of the left paddle, moving straight left at its center.
    s = GameState(
        ball_x=cfg.left_paddle_x + cfg.ball_radius + 3,
        ball_y=300.0,
        ball_vx=-6.0,
        ball_vy=0.0,
        left_y=300.0,
        right_y=300.0,
    )
    s2, ev = step(s, Action.STAY, Action.STAY, cfg, rng)
    assert ev.hit == Side.LEFT
    assert s2.ball_vx > 0 and abs(s2.ball_vy) < 1e-9


def test_fast_ball_cannot_tunnel_through_paddle() -> None:
    cfg = Config(max_ball_speed=100.0)
    rng = np.random.default_rng(0)
    s = GameState(
        ball_x=cfg.left_paddle_x + 40, ball_y=300.0, ball_vx=-60.0, ball_vy=0.0, left_y=300.0, right_y=300.0
    )
    _, ev = step(s, Action.STAY, Action.STAY, cfg, rng)
    assert ev.hit == Side.LEFT


def test_renderer_runs_headless() -> None:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame

    from environment.pong import draw

    pygame.display.init()
    pygame.font.init()
    try:
        screen = pygame.display.set_mode((int(CFG.width), int(CFG.height)))
        font = pygame.font.Font(None, 56)
        draw(screen, font, new_game(CFG, np.random.default_rng(0)), CFG, paused=False)
    finally:
        pygame.quit()


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_")]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} passed")