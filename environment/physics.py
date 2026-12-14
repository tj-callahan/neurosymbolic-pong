"""Headless, deterministic Pong physics.

This module is the single source of truth for how the game behaves. It has no
pygame import, no globals and no hidden state, so it can be used to:

* run the playable game (environment/pong.py only draws what this computes),
* generate synthetic training data for a neural network, fast and without a window,
* drive symbolic controllers, and
* serve as the reference model when stating properties in Lean.

Conventions
-----------
* Units are pixels and ticks. One call to ``step`` advances exactly one tick.
  Velocities are in pixels per tick. No floating-point time ``dt`` is involved,
  which keeps the dynamics a plain discrete-time transition function.
* The origin is the top-left corner; y grows downward (same as the screen).
* ``GameState`` is immutable. ``step`` returns a new state and never mutates.
* All randomness (serve angles) comes from a ``numpy.random.Generator`` you pass
  in, so a run is fully reproducible from its seed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from enum import IntEnum

import numpy as np


class Action(IntEnum):
    """What a paddle can do on one tick. Value is the direction of y motion."""

    UP = -1
    STAY = 0
    DOWN = 1


class Side(IntEnum):
    LEFT = 0
    RIGHT = 1


@dataclass(frozen=True)
class Config:
    """Every tunable constant of the game, in one place."""

    width: float = 900.0
    height: float = 600.0

    paddle_width: float = 12.0
    paddle_height: float = 90.0
    paddle_margin: float = 30.0  # distance from the side wall to the paddle's outer edge
    paddle_speed: float = 7.0  # pixels per tick

    ball_radius: float = 8.0
    serve_speed: float = 6.0  # pixels per tick
    max_ball_speed: float = 14.0
    speedup_per_hit: float = 1.05  # ball speed multiplier on each paddle hit

    max_serve_angle: float = math.radians(35)  # from horizontal
    max_bounce_angle: float = math.radians(60)  # when hitting the paddle's very edge

    @property
    def left_paddle_x(self) -> float:
        """x of the left paddle's inner (right-hand) face."""
        return self.paddle_margin + self.paddle_width

    @property
    def right_paddle_x(self) -> float:
        """x of the right paddle's inner (left-hand) face."""
        return self.width - self.paddle_margin - self.paddle_width


@dataclass(frozen=True)
class GameState:
    """A complete snapshot of the game. Paddle y values are paddle centers."""

    ball_x: float
    ball_y: float
    ball_vx: float
    ball_vy: float
    left_y: float
    right_y: float
    score_left: int = 0
    score_right: int = 0
    tick: int = 0

    def as_array(self) -> np.ndarray:
        """Continuous part of the state as a float32 vector (handy for PyTorch)."""
        return np.array(
            [self.ball_x, self.ball_y, self.ball_vx, self.ball_vy, self.left_y, self.right_y],
            dtype=np.float32,
        )


@dataclass(frozen=True)
class StepEvents:
    """What happened during one tick. Useful for logging, rewards or labels."""

    wall_bounce: bool = False
    hit: Side | None = None  # which paddle hit the ball, if any
    scored: Side | None = None  # which side won the point, if any


# --------------------------------------------------------------------------- #
# Construction
# --------------------------------------------------------------------------- #


def serve(state: GameState, cfg: Config, rng: np.random.Generator, toward: Side) -> GameState:
    """Put the ball in the center, moving toward ``toward`` at a random angle."""
    angle = rng.uniform(-cfg.max_serve_angle, cfg.max_serve_angle)
    direction = 1.0 if toward == Side.RIGHT else -1.0
    return replace(
        state,
        ball_x=cfg.width / 2,
        ball_y=cfg.height / 2,
        ball_vx=direction * cfg.serve_speed * math.cos(angle),
        ball_vy=cfg.serve_speed * math.sin(angle),
    )


def new_game(cfg: Config, rng: np.random.Generator) -> GameState:
    """A fresh game: paddles centered, score 0-0, ball served to a random side."""
    blank = GameState(
        ball_x=cfg.width / 2,
        ball_y=cfg.height / 2,
        ball_vx=0.0,
        ball_vy=0.0,
        left_y=cfg.height / 2,
        right_y=cfg.height / 2,
    )
    toward = Side.LEFT if rng.random() < 0.5 else Side.RIGHT
    return serve(blank, cfg, rng, toward)


# --------------------------------------------------------------------------- #
# Dynamics
# --------------------------------------------------------------------------- #


def move_paddle(y: float, action: Action, cfg: Config) -> float:
    """New paddle center after one tick, clamped so the paddle stays on screen."""
    half = cfg.paddle_height / 2
    return min(max(y + int(action) * cfg.paddle_speed, half), cfg.height - half)


def _bounce_off_paddle(
    ball_y: float, paddle_y: float, speed: float, direction: float, cfg: Config
) -> tuple[float, float]:
    """Outgoing velocity after a paddle hit.

    The angle depends on where the ball hit: the center sends it straight back,
    the edges send it out at ``max_bounce_angle``. This gives the player (or AI)
    real control over the ball, which is what makes Pong a game.
    """
    reach = cfg.paddle_height / 2 + cfg.ball_radius
    offset = max(-1.0, min(1.0, (ball_y - paddle_y) / reach))
    angle = offset * cfg.max_bounce_angle
    new_speed = min(speed * cfg.speedup_per_hit, cfg.max_ball_speed)
    return direction * new_speed * math.cos(angle), new_speed * math.sin(angle)


def step(
    state: GameState,
    left_action: Action,
    right_action: Action,
    cfg: Config,
    rng: np.random.Generator,
) -> tuple[GameState, StepEvents]:
    """Advance the game by one tick.

    Order of operations: move paddles, move ball, resolve wall bounce,
    resolve paddle hit, then check for a point. Paddle collision is swept
    (it checks the segment the ball travelled this tick), so a fast ball
    cannot pass through a paddle between frames.
    """
    left_y = move_paddle(state.left_y, left_action, cfg)
    right_y = move_paddle(state.right_y, right_action, cfg)

    x0, y0 = state.ball_x, state.ball_y
    vx, vy = state.ball_vx, state.ball_vy
    x, y = x0 + vx, y0 + vy
    r = cfg.ball_radius

    # Top/bottom walls: reflect the position, not just the velocity,
    # so the ball never ends a tick inside a wall.
    wall_bounce = False
    if y - r < 0:
        y, vy, wall_bounce = 2 * r - y, -vy, True
    elif y + r > cfg.height:
        y, vy, wall_bounce = 2 * (cfg.height - r) - y, -vy, True

    hit: Side | None = None
    half = cfg.paddle_height / 2 + r  # vertical reach of a paddle, ball radius included

    # Left paddle: the ball's left edge crossed the paddle's face this tick.
    face = cfg.left_paddle_x
    if vx < 0 and x0 - r >= face > x - r:
        t = (x0 - r - face) / (x0 - x)  # fraction of the tick when it crossed
        y_at_face = y0 + t * (y - y0)
        if abs(y_at_face - left_y) <= half:
            vx, vy = _bounce_off_paddle(y_at_face, left_y, math.hypot(vx, vy), +1.0, cfg)
            x = face + r
            y = y_at_face
            hit = Side.LEFT

    # Right paddle: mirror image.
    face = cfg.right_paddle_x
    if vx > 0 and x0 + r <= face < x + r:
        t = (face - (x0 + r)) / (x - x0)
        y_at_face = y0 + t * (y - y0)
        if abs(y_at_face - right_y) <= half:
            vx, vy = _bounce_off_paddle(y_at_face, right_y, math.hypot(vx, vy), -1.0, cfg)
            x = face - r
            y = y_at_face
            hit = Side.RIGHT

    new_state = replace(
        state,
        ball_x=x,
        ball_y=y,
        ball_vx=vx,
        ball_vy=vy,
        left_y=left_y,
        right_y=right_y,
        tick=state.tick + 1,
    )

    # Scoring: the ball fully left the court. The loser receives the next serve.
    scored: Side | None = None
    if x + r < 0:
        scored = Side.RIGHT
        new_state = serve(replace(new_state, score_right=state.score_right + 1), cfg, rng, Side.LEFT)
    elif x - r > cfg.width:
        scored = Side.LEFT
        new_state = serve(replace(new_state, score_left=state.score_left + 1), cfg, rng, Side.RIGHT)

    return new_state, StepEvents(wall_bounce=wall_bounce, hit=hit, scored=scored)