"""Generate a training dataset from the Pong physics.

Each row is one serve toward the right player:
    inputs : x, y, vx, vy   (ball state at the moment of the serve)
    targets: ticks          (how many ticks until the ball reaches the right paddle's x)
             y_arrive       (the ball's y at that moment)

Run from the project root:  python -m experiments.collect
"""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from environment.physics import Action, Config, Side, new_game, serve, step

NUM_GAMES = 50_000
OUT = Path("data/intercepts.csv")

cfg = Config()
rng = np.random.default_rng(0)  # fixed seed -> same dataset every run

rows = []
for _ in range(NUM_GAMES):
    # Start a game and serve the ball toward the right paddle.
    state = new_game(cfg, rng)
    state = serve(state, cfg, rng, toward=Side.RIGHT)

    # Randomise where the ball starts, so the data covers the whole court.
    speed = rng.uniform(cfg.serve_speed, cfg.max_ball_speed)
    angle = rng.uniform(-cfg.max_bounce_angle, cfg.max_bounce_angle)
    state = replace(
        state,
        ball_x=rng.uniform(cfg.paddle_margin + cfg.paddle_width, cfg.width * 0.8),
        ball_y=rng.uniform(cfg.ball_radius, cfg.height - cfg.ball_radius),
        ball_vx=speed * np.cos(angle),
        ball_vy=speed * np.sin(angle),
    )

    # Inputs: the ball at the start.
    x0, y0, vx0, vy0 = state.ball_x, state.ball_y, state.ball_vx, state.ball_vy

    # Step the game forward (paddles idle) until the ball reaches the right
    # paddle's x position. That tick count and the ball's y are the labels.
    face = cfg.right_paddle_x
    ticks = 0
    while state.ball_x + cfg.ball_radius < face:
        state, events = step(state, Action.STAY, Action.STAY, cfg, rng)
        ticks += 1
        if events.hit is not None or events.scored is not None:
            break  # the paddle touched it (or it scored): it has arrived

    rows.append([x0, y0, vx0, vy0, ticks, state.ball_y])

df = pd.DataFrame(rows, columns=["x", "y", "vx", "vy", "ticks", "y_arrive"])
OUT.parent.mkdir(exist_ok=True)
df.to_csv(OUT, index=False)
print(df.head())
print(f"saved {len(df)} rows to {OUT}")