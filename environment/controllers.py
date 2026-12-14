"""Controllers: anything that looks at the game and picks a paddle action.

A controller is just a function ``(state, cfg, side) -> Action``. Human input,
a hand-written rule, a neural network or a neurosymbolic agent all plug into
the game the same way, and none of them need pygame.
"""

from __future__ import annotations

from typing import Callable

from environment.physics import Action, Config, GameState, Side

Controller = Callable[[GameState, Config, Side], Action]


def idle(state: GameState, cfg: Config, side: Side) -> Action:
    """Never moves. Useful as a baseline and in tests."""
    return Action.STAY


def ball_follower(state: GameState, cfg: Config, side: Side) -> Action:
    """Naive baseline: move the paddle toward the ball's current height.

    It ignores where the ball is going, so it loses to fast, steep shots.
    Beating it by *predicting* the ball is a natural first goal for the project.
    """
    paddle_y = state.left_y if side == Side.LEFT else state.right_y
    dead_zone = cfg.paddle_speed  # avoid jittering when already lined up
    if state.ball_y < paddle_y - dead_zone:
        return Action.UP
    if state.ball_y > paddle_y + dead_zone:
        return Action.DOWN
    return Action.STAY