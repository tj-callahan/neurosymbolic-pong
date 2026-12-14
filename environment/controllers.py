"""Controllers: anything that looks at the game and picks a paddle action.

A controller is just a function ``(state, cfg, side) -> Action``. Human input,
a hand-written rule, a neural network or a neurosymbolic agent all plug into
the game the same way, and none of them need pygame.
"""

from __future__ import annotations

from typing import Callable

from environment.physics import Action, Config, GameState, Side

import torch
from neural.model import NeuralNetwork

_ckpt = torch.load("data/intercept_mlp.pt")
_model = NeuralNetwork()
_model.load_state_dict(_ckpt["weights"])
_model.eval()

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

def mlp_controller(state: GameState, cfg: Config, side:Side):
    if state.ball_vx < 0:
        predicted_y = cfg.height/2
    else:
        x = torch.tensor([[state.ball_x, state.ball_y, state.ball_vx, state.ball_vy]],dtype=torch.float32)
        x = (x - _ckpt["x_mean"]) / (_ckpt["x_std"] + 1e-8)
        with torch.no_grad():
            predicted_y = _model(x).item() * 600
    paddle_y = state.right_y
    dead_zone = cfg.paddle_speed
    if predicted_y < paddle_y - dead_zone:
        return Action.UP
    if predicted_y > paddle_y + dead_zone:
        return Action.DOWN
    return Action.STAY