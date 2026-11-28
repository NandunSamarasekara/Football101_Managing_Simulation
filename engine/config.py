"""
engine/config.py — All tunable constants for the football-manager engine.

Nothing here should be hard-coded inside logic functions; import from this
module instead so numbers are easy to find, adjust, and test.
"""
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Pitch
# ---------------------------------------------------------------------------
PITCH_WIDTH: float = 105.0   # metres (x-axis, left → right)
PITCH_HEIGHT: float = 68.0   # metres (y-axis, top → bottom)

# ---------------------------------------------------------------------------
# Passing accuracy
# ---------------------------------------------------------------------------
# Minimum accuracy fraction so a 0-skill passer still has a finite error radius
MIN_PASSING_ACCURACY: float = 0.05

# Extra error added per nearby pressuring defender (multiplicative factor)
PRESSURE_ERROR_PER_DEFENDER: float = 0.12

# Per-pass-type multiplier applied to the base error radius
# Higher = more error for that pass type at the same skill/distance
PASS_TYPE_ERROR_FACTOR: dict[str, float] = {
    "short_pass": 1.0,
    "long_pass":  2.2,   # noticeably larger than short
}

# ---------------------------------------------------------------------------
# Interception
# ---------------------------------------------------------------------------
# Metres around a defender within which they can reach a pass
INTERCEPT_REACH_RADIUS: float = 3.0

# Interception chance is scaled by how close to the line the defender is;
# these caps and weights tune that curve.
MAX_INTERCEPT_CHANCE: float = 0.75
INTERCEPT_POSITIONING_WEIGHT: float = 0.6   # fraction of chance from positioning skill
INTERCEPT_CLOSENESS_WEIGHT: float = 0.4     # fraction from proximity to pass line

# Reduction multiplier applied to intercept chance for aerial / long passes
AERIAL_INTERCEPT_REDUCTION: float = 0.5
LONG_PASS_INTERCEPT_REDUCTION: float = 0.65

# ---------------------------------------------------------------------------
# Ball carry / dribbling
# ---------------------------------------------------------------------------
CARRY_BASE_LOSS_CHANCE: float = 0.05        # base probability of losing ball
CARRY_PRESSURE_PENALTY: float = 0.07        # added per nearby opponent
CARRY_SPRINT_PENALTY: float = 0.05          # added when player is sprinting
CARRY_FATIGUE_THRESHOLD: float = 40.0       # energy below this triggers fatigue penalty
CARRY_FATIGUE_PENALTY: float = 0.06         # added when energy < threshold
CARRY_BALL_CONTROL_REDUCTION: float = 0.004 # subtracted per ball_control point
CARRY_MAX_LOSS_CHANCE: float = 0.60         # hard cap

# ---------------------------------------------------------------------------
# Loose ball
# ---------------------------------------------------------------------------
LOOSE_BALL_MAX_REACH: float = 15.0          # metres; players outside this ignore the ball
CONTEST_TIME_MARGIN: float = 0.3            # seconds; if top-two arrive within this, contest
LOOSE_BALL_CONTEST_RANDOM_WEIGHT: float = 0.3  # fraction of score from rng in a contest

# Speed is effective_speed = speed * (energy / 100); minimum to avoid div-by-zero
MIN_EFFECTIVE_SPEED: float = 0.5            # m/s
LOOSE_BALL_PICKUP_RADIUS: float = 2.0       # metres; a loose ball in open play is only won by players this close
LOOSE_BALL_CHASERS_PER_TEAM: int = 2        # nearest N players of each team sprint to a loose ball
LOOSE_BALL_GK_CHASE_RADIUS: float = 10.0    # the keeper only joins the chase if the ball is this close
LOOSE_BALL_LOSER_COOLDOWN_TICKS: int = 2    # a player who just lost the ball can't re-collect it straight away

# ---------------------------------------------------------------------------
# Tactics
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TacticConfig:
    line_shift_x: float       # shifts all outfield targets up/down pitch (norm units)
    compactness: float        # 0-1, pulls target y toward 0.5 (centre line)
    press_radius_mult: float  # multiplier for each role's press_radius_m
    pass_accuracy_mod: float  # added to passer accuracy fraction
    stamina_drain_mult: float # multiplier on energy drain per tick
    foul_chance_mult: float   # multiplier on foul probability

TACTICS: dict[str, TacticConfig] = {
    "balanced": TacticConfig(
        line_shift_x=0.00, compactness=0.10, press_radius_mult=1.00,
        pass_accuracy_mod=0.00, stamina_drain_mult=1.00, foul_chance_mult=1.00,
    ),
    "high_press": TacticConfig(
        line_shift_x=0.08, compactness=0.05, press_radius_mult=1.50,
        pass_accuracy_mod=-0.03, stamina_drain_mult=1.40, foul_chance_mult=1.30,
    ),
    "low_block": TacticConfig(
        line_shift_x=-0.10, compactness=0.25, press_radius_mult=0.70,
        pass_accuracy_mod=0.00, stamina_drain_mult=0.85, foul_chance_mult=0.90,
    ),
    "possession": TacticConfig(
        line_shift_x=0.00, compactness=0.00, press_radius_mult=0.80,
        pass_accuracy_mod=0.05, stamina_drain_mult=1.10, foul_chance_mult=0.80,
    ),
}

# ---------------------------------------------------------------------------
# Movement
# ---------------------------------------------------------------------------
MIN_SPEED_MPS: float = 2.0        # slowest player at 0 speed skill (m/s)
MAX_SPEED_MPS: float = 9.0        # fastest player at 100 speed skill (m/s)
SPRINT_MULTIPLIER: float = 1.35   # speed multiplier when sprinting
DRIBBLE_SPEED_MULTIPLIER: float = 0.80 # speed multiplier when carrying ball
ENERGY_SPEED_SCALE: float = 0.30  # fraction of speed lost at 0 energy
MIN_TEAMMATE_SPACING: float = 1.5 # metres; collision avoidance threshold
MAX_PRESSERS_PER_TEAM: int = 2    # max simultaneous auto-pressers per team
PHASE_BLEND_TICKS: int = 2        # ticks to fully transition attack/defend phase
GK_MAX_X_NORM: float = 0.15       # GK clamped to x < this in team-local coords

# ---------------------------------------------------------------------------
# Tackle & Fouls
# ---------------------------------------------------------------------------
TACKLE_RADIUS: float = 2.0           # metres within which tackle is attempted
TACKLE_COOLDOWN_TICKS: int = 3       # ticks between tackle attempts
TACKLE_RECOVERY_TICKS: int = 4       # ticks of recovery after failed tackle
TACKLE_BASE_SUCCESS: float = 0.35    # base probability of winning tackle
TACKLE_SKILL_WEIGHT: float = 1.00    # weight of (tackling - dribbling)/100 diff
TACKLE_RANDOM_RANGE: float = 0.30    # uniform random ± half this added to quality

# Foul probabilities
BASE_FOUL: float = 0.03              # base probability of a foul on tackle
AGGRESSION_W: float = 0.002          # added per point of tackler aggression
FAILED_TACKLE_BONUS: float = 0.08    # added foul chance if tackle failed
BEHIND_TACKLE_BONUS: float = 0.06    # added foul chance if tackle from behind
SKILL_W: float = 0.002               # subtracted per point of tackling skill
MAX_FOUL_CHANCE: float = 0.85        # clamp ceiling for foul probability
BEHIND_ANGLE_THRESHOLD: float = 0.5  # dot product threshold for behind tackle

# Card weights & scoring opportunity
CARD_BASE_YELLOW: float = 0.06       # base probability a foul results in yellow
CARD_BASE_RED: float = 0.01          # base probability a foul results in straight red
CARD_AGGRESSION_W: float = 0.002     # added yellow chance per aggression
CARD_BEHIND_BONUS: float = 0.08      # added card severity if from behind
CARD_BEHIND_RED_BONUS: float = 0.02     # added straight-red chance if from behind
GOAL_SCORING_ZONE: float = 16.0      # metres from goal line to count as scoring opportunity
DOGSO_RED_BONUS: float = 0.25        # denying obvious goal-scoring opportunity bonus to red

# ---------------------------------------------------------------------------
# Shooting
# ---------------------------------------------------------------------------
SHOOT_MAX_RANGE: float = 30.0        # metres from goal mouth; order invalid beyond this
GK_SAVE_BASE: float = 0.50           # base keeper save fraction
GK_SAVE_SKILL_WEIGHT: float = 0.004  # added per positioning skill point
GOAL_MOUTH_WIDTH: float = 7.32       # metres (real goal width)
GOAL_MOUTH_Y_CENTER: float = 34.0    # metres from top-left origin
GOAL_Y_MIN: float = GOAL_MOUTH_Y_CENTER - GOAL_MOUTH_WIDTH / 2.0 # 30.34
GOAL_Y_MAX: float = GOAL_MOUTH_Y_CENTER + GOAL_MOUTH_WIDTH / 2.0 # 37.66

# Penalty boxes (metres)
PENALTY_BOX_DEPTH: float = 16.5      # metres from goal line
PENALTY_BOX_WIDTH: float = 40.32     # metres width
PENALTY_BOX_Y_MIN: float = (PITCH_HEIGHT - PENALTY_BOX_WIDTH) / 2.0 # 13.84
PENALTY_BOX_Y_MAX: float = PENALTY_BOX_Y_MIN + PENALTY_BOX_WIDTH   # 54.16

# ---------------------------------------------------------------------------
# In-flight ball
# ---------------------------------------------------------------------------
PASS_SPEED_MPS: float = 18.0           # ground pass ball speed
LONG_PASS_SPEED_MPS: float = 24.0     # aerial pass ball speed
RECEIVER_PROXIMITY_BONUS: float = 3.0 # extra metres of effective reach for intended receiver
OUT_OF_BOUNDS_MARGIN: float = 8.0     # how far past the lines a pass may land / a carrier may run (metres)

# ---------------------------------------------------------------------------
# Simulation loop & Match Clock
# ---------------------------------------------------------------------------
TICKS_PER_TURN: int = 20
DT: float = 0.5                       # seconds per tick (10s real turn)
MATCH_SECONDS_PER_TURN_SCALE: float = 9.0 # 1 turn = 10s * 9 = 90 match seconds
HALF_TIME_SECONDS: float = 2700.0     # 45 match minutes
FULL_TIME_SECONDS: float = 5400.0     # 90 match minutes

# ---------------------------------------------------------------------------
# Energy
# ---------------------------------------------------------------------------
ENERGY_DRAIN_BASE: float = 0.30    # energy lost per tick (jogging)
ENERGY_DRAIN_SPRINT: float = 0.80  # energy lost per tick (sprinting)

# ---------------------------------------------------------------------------
# Proximity / pressure
# ---------------------------------------------------------------------------
NEARBY_OPPONENT_RADIUS: float = 3.0  # metres; counts defenders for carry-loss

# ---------------------------------------------------------------------------
# Set Pieces
# ---------------------------------------------------------------------------
# Throw-in
LONG_THROW_MIN_STRENGTH: int = 70    # strength required to attempt long throw
THROW_IN_ERROR_FACTOR: float = 0.8
LONG_THROW_ERROR_FACTOR: float = 1.8
TIGHT_MARKING_INTERCEPT_BONUS: float = 0.15

# Goal kick
SHORT_GK_ERROR_FACTOR: float = 0.6
LONG_GK_ERROR_FACTOR: float = 2.0
HIGH_PRESS_GK_INTERCEPT_BONUS: float = 0.25

# Corner
CORNER_AERIAL_TYPE_FACTOR: float = 1.5
CORNER_W_AERIAL: float = 0.45
CORNER_W_STRENGTH: float = 0.35
CORNER_W_POSITIONING: float = 0.20
HEADER_ACCURACY_PENALTY: float = 0.25
CORNER_BOX_FOUL_CHANCE: float = 0.04
NEAR_POST_BLOCK_BONUS: float = 0.30

# Free kick
DIRECT_FK_MAX_DIST: float = 32.0     # metres from goal line
WALL_MIN_DIST: float = 9.15          # metres minimum wall distance
WALL_BLOCK_PER_PLAYER: float = 0.08  # wall block probability per player
FK_KEEPER_SIDE_BONUS: float = 0.25   # keeper save bonus if guessed correct side

# Penalty
PENALTY_SPOT_DIST: float = 11.0      # metres from goal line
BASE_PEN_MISS: float = 0.18          # base penalty miss rate
PEN_FINISHING_W: float = 0.0015      # finishing skill reduction to miss rate
POWER_MISS_PENALTY: float = 0.10     # extra miss chance on power penalty
BASE_PEN_SAVE: float = 0.40          # base penalty save chance when dive matches
PEN_GK_POSITIONING_W: float = 0.003  # positioning bonus to penalty save
POWER_SAVE_REDUCTION: float = 0.15   # power shot reduction to keeper save chance
PEN_UNLUCKY_SAVE_CHANCE: float = 0.05# save chance when diving wrong way
