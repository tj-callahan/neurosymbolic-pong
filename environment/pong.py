"""Playable Pong window.

This file only draws the game and turns keyboard input into actions. All rules
live in environment/physics.py.

Run from the project root:

    python -m environment.pong                      # you (W/S) vs. baseline AI
    python -m environment.pong --right human        # two players: W/S and Up/Down
    python -m environment.pong --left ai --seed 7   # watch AI vs. AI

Keys: W/S left paddle, Up/Down right paddle, Space pause, R restart, Esc quit.
"""

from __future__ import annotations

import argparse

import numpy as np
import pygame

from environment.controllers import Controller, ball_follower, mlp_controller
from environment.physics import Action, Config, GameState, Side, new_game, step

TICKS_PER_SECOND = 60  # physics rate; fixed, independent of the frame rate
MAX_TICKS_PER_FRAME = 5  # don't spiral if the window stalls (e.g. while dragged)

BACKGROUND = (15, 15, 20)
FOREGROUND = (240, 240, 240)
DIM = (70, 70, 70)


def keyboard_controller(up_key: int, down_key: int) -> Controller:
    """Build a controller that reads two keys from the live keyboard."""

    def control(state: GameState, cfg: Config, side: Side) -> Action:
        keys = pygame.key.get_pressed()
        if keys[up_key] and not keys[down_key]:
            return Action.UP
        if keys[down_key] and not keys[up_key]:
            return Action.DOWN
        return Action.STAY

    return control


def draw(screen: pygame.Surface, font: pygame.font.Font, state: GameState, cfg: Config, paused: bool) -> None:
    screen.fill(BACKGROUND)

    # Dashed center line
    for y in range(0, int(cfg.height), 30):
        pygame.draw.rect(screen, DIM, (cfg.width / 2 - 1, y, 2, 15))

    # Paddles (y in the state is the paddle center)
    for x_outer, y in ((cfg.paddle_margin, state.left_y), (cfg.right_paddle_x, state.right_y)):
        rect = pygame.Rect(0, 0, cfg.paddle_width, cfg.paddle_height)
        rect.topleft = (round(x_outer), round(y - cfg.paddle_height / 2))
        pygame.draw.rect(screen, FOREGROUND, rect)

    pygame.draw.circle(screen, FOREGROUND, (round(state.ball_x), round(state.ball_y)), round(cfg.ball_radius))

    score = font.render(f"{state.score_left}   {state.score_right}", True, FOREGROUND)
    screen.blit(score, score.get_rect(midtop=(cfg.width / 2, 20)))

    if paused:
        label = font.render("PAUSED", True, DIM)
        screen.blit(label, label.get_rect(center=(cfg.width / 2, cfg.height / 2)))

    pygame.display.flip()


def run(left: Controller, right: Controller, cfg: Config, seed: int | None) -> None:
    pygame.display.init()  # no audio needed; skips the sound system entirely
    pygame.font.init()
    try:
        screen = pygame.display.set_mode((int(cfg.width), int(cfg.height)))
        pygame.display.set_caption("Neurosymbolic Pong")
        font = pygame.font.Font(None, 56)
        clock = pygame.time.Clock()

        rng = np.random.default_rng(seed)
        state = new_game(cfg, rng)
        paused = False
        tick_ms = 1000 / TICKS_PER_SECOND
        lag_ms = 0.0

        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_SPACE:
                        paused = not paused
                    elif event.key == pygame.K_r:
                        rng = np.random.default_rng(seed)
                        state = new_game(cfg, rng)

            # Fixed timestep: physics always advances in whole 1/60 s ticks,
            # however fast or slow the frames are drawn.
            lag_ms = min(lag_ms + clock.tick(TICKS_PER_SECOND), MAX_TICKS_PER_FRAME * tick_ms)
            while lag_ms >= tick_ms:
                lag_ms -= tick_ms
                if not paused:
                    state, _ = step(
                        state,
                        left(state, cfg, Side.LEFT),
                        right(state, cfg, Side.RIGHT),
                        cfg,
                        rng,
                    )

            draw(screen, font, state, cfg, paused)
    finally:
        pygame.quit()


def main() -> None:
    parser = argparse.ArgumentParser(description="Neurosymbolic Pong")
    parser.add_argument("--left", choices=["human", "ai"], default="human")
    parser.add_argument("--right", choices=["human", "ai"], default="ai")
    parser.add_argument("--seed", type=int, default=None, help="fix the serve angles")
    args = parser.parse_args()

    left = keyboard_controller(pygame.K_w, pygame.K_s) if args.left == "human" else ball_follower
    right = keyboard_controller(pygame.K_UP, pygame.K_DOWN) if args.right == "human" else mlp_controller
    run(left, right, Config(), args.seed)


if __name__ == "__main__":
    main()