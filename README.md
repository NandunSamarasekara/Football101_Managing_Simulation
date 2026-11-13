# Football Manager

A two-player, hot-seat, turn-based football manager game viewed top-down.

## Overview

Each human is a manager: they pick a formation and players, then each turn they give orders
(`run`, `short_pass`, `long_pass`, `dribble`, `tackle`) to up to 3 players and choose a team
tactic. After both submit, a 10-second simulation runs (20 ticks of 0.5 s). The other 8
players per team move automatically based on their role.

## Pitch

- Dimensions: **105 m × 68 m**
- Origin: **top-left**
- Coordinates in metres

## Project Layout

```
engine/        Pure Python simulation engine (no Pygame, no UI imports)
  config.py    All tunable constants
  models.py    Vec2, Player, Ball, Team dataclasses
  physics.py   Ball movement and distance helpers
  actions.py   Pass / carry / loose-ball resolution
  simulation.py Tick loop (stub)
  events.py    Fouls / set-pieces (stub)
data/
  formations/  JSON formation files (anchor positions as 0-1 fractions)
ui/            Pygame front-end (not yet implemented)
tests/         pytest suite
```

## Quickstart

```bash
pip install -e ".[dev]"
pytest
```

## Constraints

- Python 3.11+ standard library + pytest only (NumPy / Pygame come later)
- Engine is fully deterministic given a seed (`random.Random` injected everywhere)
- All magic numbers live in `engine/config.py`
- Skills are integers 0–100

