"""ui/app.py — Pygame front-end for the turn-based football manager engine.

Run with:  python scripts/play_ui.py     (or: python -m ui.app from the project root)

Modes: vs Bot (you manage Red Dragons), Hot-seat (two humans), Watch (bot vs bot).
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Callable

import pygame

import engine.config as cfg
from engine.match import MatchController, default_choice
from engine.models import BallState, Event, EventType, GamePhase, Vec2
from engine.orders import Order, OrderType, TeamOrders
from engine.physics import shot_distance
from engine.setpieces import (
    CornerAttackChoice, CornerDefendChoice, FreeKickAttackChoice, FreeKickDefendChoice,
    GoalKickAttackChoice, GoalKickDefendChoice, PenaltyAttackChoice, PenaltyDefendChoice,
    ThrowInAttackChoice, ThrowInDefendChoice,
)
from ui.bot import attacking_goal_x, bot_orders
from ui.teams import create_team

# --------------------------------------------------------------------------- layout
W, H = 1280, 800
S = 8.0                                   # pixels per metre
PX, PY = 30, 96                           # pitch top-left on screen
PW, PH = int(cfg.PITCH_WIDTH * S), int(cfg.PITCH_HEIGHT * S)
RX, RW = 890, 360                         # right panel

C = {
    "bg": (24, 28, 36), "panel": (36, 42, 54), "panel2": (46, 54, 68), "text": (232, 236, 242),
    "dim": (150, 160, 175), "accent": (255, 205, 60), "good": (90, 200, 120), "bad": (230, 90, 90),
    "grass1": (46, 125, 58), "grass2": (52, 135, 64), "line": (235, 240, 235),
    "home": (214, 60, 60), "away": (60, 110, 225), "gk_home": (240, 150, 60), "gk_away": (60, 200, 200),
}
TEAM_COLOR = {"home": C["home"], "away": C["away"]}

ACTIONS = [
    (OrderType.RUN, "RUN"), (OrderType.SHORT_PASS, "SHORT PASS"), (OrderType.LONG_PASS, "LONG PASS"),
    (OrderType.DRIBBLE, "DRIBBLE"), (OrderType.TACKLE, "TACKLE"), (OrderType.SHOOT, "SHOOT"),
]
ORDER_COLOR = {
    OrderType.RUN: (120, 220, 255), OrderType.SHORT_PASS: (255, 255, 255), OrderType.LONG_PASS: (255, 160, 255),
    OrderType.DRIBBLE: (255, 220, 90), OrderType.TACKLE: (255, 110, 90), OrderType.SHOOT: (255, 140, 40),
}
PHASE_NAME = {
    GamePhase.KICKOFF: "Kick-off", GamePhase.PLAYING: "Open play", GamePhase.THROW_IN: "Throw-in",
    GamePhase.GOAL_KICK: "Goal kick", GamePhase.CORNER: "Corner", GamePhase.FREE_KICK: "Free kick",
    GamePhase.PENALTY: "Penalty", GamePhase.FULL_TIME: "Full time",
}
LOG_EVENTS = {
    EventType.GOAL: ("GOAL!", (255, 215, 0)), EventType.SHOT: ("takes a shot", None),
    EventType.SAVE: ("save by keeper", None), EventType.FOUL: ("foul", None),
    EventType.YELLOW_CARD: ("YELLOW card", (255, 220, 60)), EventType.RED_CARD: ("RED card", (255, 70, 70)),
    EventType.INTERCEPTED: ("intercepts the pass", None), EventType.TACKLE_WON: ("wins the tackle", None),
    EventType.TACKLE_LOST: ("loses the tackle", C["dim"]), EventType.BALL_WON: ("wins the ball", None),
    EventType.CARRY_LOST: ("loses the ball", C["dim"]), EventType.BALL_OUT: ("ball out of play", C["dim"]),
    EventType.HALF_TIME: ("HALF TIME", (255, 255, 255)), EventType.FULL_TIME: ("FULL TIME", (255, 255, 255)),
    EventType.PASS_COMPLETED: ("completes a pass", C["dim"]),
    EventType.ORDER_REJECTED: ("order rejected", C["bad"]),
}


# --------------------------------------------------------------------------- small helpers
def to_screen(v: Vec2) -> tuple[int, int]:
    return int(PX + v.x * S), int(PY + v.y * S)


OUT_AIM_M = 1.5   # how far past a line a run/dribble target may be aimed (to take the ball out of play)


def to_pitch(px: int, py: int, margin: float = 0.0) -> Vec2:
    return Vec2(min(max((px - PX) / S, -margin), cfg.PITCH_WIDTH + margin),
                min(max((py - PY) / S, -margin), cfg.PITCH_HEIGHT + margin))


def lerp_v(a: Vec2, b: Vec2, t: float) -> Vec2:
    return Vec2(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t)


def wrap(text: str, font: pygame.font.Font, width: int) -> list[str]:
    lines, cur = [], ""
    for word in text.split():
        trial = f"{cur} {word}".strip()
        if font.size(trial)[0] <= width:
            cur = trial
        else:
            if cur:
                lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines or [""]


@dataclass
class Frame:
    pos: dict[str, Vec2]
    ball: Vec2
    carrier: str | None


@dataclass
class Button:
    rect: pygame.Rect
    label: str | Callable[[], str]
    cb: Callable[[], None]
    enabled: Callable[[], bool] = lambda: True
    visible: Callable[[], bool] = lambda: True
    active: Callable[[], bool] = lambda: False
    primary: bool = False

    def text(self) -> str:
        return self.label() if callable(self.label) else self.label


@dataclass
class Field:
    """One cyclable option in a set-piece choice panel."""
    key: str
    label: str
    options: list[tuple[Any, str]]
    index: int = 0

    @property
    def value(self) -> Any:
        return self.options[self.index][0]

    @property
    def text(self) -> str:
        return self.options[self.index][1]

    def step(self, d: int) -> None:
        self.index = (self.index + d) % len(self.options)


# --------------------------------------------------------------------------- app
class App:
    def __init__(self) -> None:
        pygame.init()
        pygame.display.set_caption("Football Manager 101")
        self.screen = pygame.display.set_mode((W, H))
        self.clock = pygame.time.Clock()
        names = "segoeui,calibri,arial,helvetica"
        self.f_s = pygame.font.SysFont(names, 13)
        self.f_m = pygame.font.SysFont(names, 16)
        self.f_b = pygame.font.SysFont(names, 18, bold=True)
        self.f_l = pygame.font.SysFont(names, 28, bold=True)
        self.f_n = pygame.font.SysFont(names, 22, bold=True)
        self.f_xl = pygame.font.SysFont(names, 54, bold=True)
        self.pitch_surf = self.build_pitch()

        self.mode = "menu"            # menu | handoff | plan | setpiece | anim | fulltime
        self.kind = "bot"
        self.humans: list[str] = []
        self.ctrl: MatchController | None = None
        self.rng = random.Random()
        self.queue: list[str] = []
        self.cur = "home"
        self.pending: dict[str, Any] = {}
        self.prompt = None
        self.orders: list[Order] = []
        self.selected: str | None = None
        self.action: OrderType | None = None
        self.fields: list[Field] = []
        self.field_rects: list[pygame.Rect] = []
        self.log: list[tuple[str, tuple[int, int, int]]] = []
        self.toast_text = ""
        self.toast_until = 0.0
        self.banner = ""
        self.banner_until = 0.0
        self.anim: dict[str, Any] | None = None
        self.speed = 1.0
        self.shown_score = (0, 0)
        self.min_from = self.min_to = 0
        self.running = True
        self.build_buttons()

    # ------------------------------------------------------------------ static drawing
    def build_pitch(self) -> pygame.Surface:
        s = pygame.Surface((PW, PH))
        n = 14
        for i in range(n):
            pygame.draw.rect(s, C["grass1"] if i % 2 == 0 else C["grass2"], (i * PW // n, 0, PW // n + 1, PH))
        ln = C["line"]
        pygame.draw.rect(s, ln, (0, 0, PW, PH), 2)
        pygame.draw.line(s, ln, (PW // 2, 0), (PW // 2, PH), 2)
        pygame.draw.circle(s, ln, (PW // 2, PH // 2), int(9.15 * S), 2)
        pygame.draw.circle(s, ln, (PW // 2, PH // 2), 3)
        for side in (0, 1):
            for depth, width in ((16.5, 40.32), (5.5, 18.32)):
                w, h = int(depth * S), int(width * S)
                x = 0 if side == 0 else PW - w
                pygame.draw.rect(s, ln, (x, PH // 2 - h // 2, w, h), 2)
            spot = int(11 * S) if side == 0 else PW - int(11 * S)
            pygame.draw.circle(s, ln, (spot, PH // 2), 3)
        return s

    def draw_text(self, text: str, font: pygame.font.Font, color, pos, anchor: str = "topleft") -> pygame.Rect:
        img = font.render(text, True, color)
        r = img.get_rect()
        setattr(r, anchor, pos)
        self.screen.blit(img, r)
        return r

    def panel(self, rect: pygame.Rect, title: str | None = None) -> None:
        pygame.draw.rect(self.screen, C["panel"], rect, border_radius=8)
        if title:
            self.draw_text(title, self.f_b, C["accent"], (rect.x + 12, rect.y + 8))

    # ------------------------------------------------------------------ buttons
    def build_buttons(self) -> None:
        B = Button
        self.buttons: list[Button] = []
        add = self.buttons.append
        menu = lambda: self.mode == "menu"
        cx = W // 2 - 190
        add(B(pygame.Rect(cx, 330, 380, 56), "Play vs Bot  (you manage Red Dragons)", lambda: self.new_match("bot"), visible=menu, primary=True))
        add(B(pygame.Rect(cx, 400, 380, 56), "Hot-seat  (2 human managers)", lambda: self.new_match("hotseat"), visible=menu))
        add(B(pygame.Rect(cx, 470, 380, 56), "Watch  (bot vs bot)", lambda: self.new_match("watch"), visible=menu))
        add(B(pygame.Rect(cx, 540, 380, 44), "Quit", self.quit, visible=menu))

        in_match = lambda: self.mode in ("plan", "setpiece", "anim", "handoff")
        for i, (label, spd) in enumerate((("Slow", 0.6), ("Normal", 1.0), ("Fast", 2.5))):
            add(B(pygame.Rect(W - 290 + i * 58, 24, 54, 28), label, (lambda s=spd: setattr(self, "speed", s)),
                  visible=in_match, active=(lambda s=spd: self.speed == s)))
        add(B(pygame.Rect(W - 108, 24, 94, 28), "Skip (Space)", self.skip_anim, visible=lambda: self.mode == "anim"))
        add(B(pygame.Rect(W - 108, 24, 94, 28), "Menu", lambda: setattr(self, "mode", "menu"),
              visible=lambda: self.mode in ("plan", "setpiece", "handoff")))

        # action toolbar under the pitch
        plan = lambda: self.mode == "plan"
        for i, (ot, label) in enumerate(ACTIONS):
            add(B(pygame.Rect(PX + i * 142, 652, 134, 42), label, (lambda o=ot: self.choose_action(o)),
                  enabled=(lambda o=ot: self.action_enabled(o)), visible=plan, active=(lambda o=ot: self.action == o)))
        add(B(pygame.Rect(RX + 12, 126, RW - 24, 30), lambda: f"Tactic: {self.my_team().tactic.replace('_', ' ').title()}   (click to change)",
              self.cycle_tactic, visible=plan))
        for i in range(3):
            add(B(pygame.Rect(RX + RW - 40, 170 + i * 40, 28, 28), "x", (lambda i=i: self.remove_order(i)),
                  visible=(lambda i=i: self.mode == "plan" and i < len(self.orders))))
        submit_vis = lambda: self.mode in ("plan", "setpiece")
        add(B(pygame.Rect(RX + 12, 326, RW - 24, 42), lambda: "SUBMIT ORDERS  (Enter)", self.submit_current, visible=submit_vis, primary=True))
        add(B(pygame.Rect(W // 2 - 120, 440, 240, 52), "Ready  (Space)", self.enter_plan, visible=lambda: self.mode == "handoff", primary=True))
        add(B(pygame.Rect(W // 2 - 220, 640, 200, 48), "Play again", lambda: self.new_match(self.kind), visible=lambda: self.mode == "fulltime", primary=True))
        add(B(pygame.Rect(W // 2 + 20, 640, 200, 48), "Main menu", lambda: setattr(self, "mode", "menu"), visible=lambda: self.mode == "fulltime"))

    def draw_button(self, b: Button, mouse) -> None:
        en = b.enabled()
        hot = en and b.rect.collidepoint(mouse)
        if b.active():
            col = C["accent"]
        elif b.primary:
            col = (70, 160, 100) if not hot else (90, 190, 120)
        else:
            col = C["panel2"] if not hot else (66, 78, 98)
        if not en:
            col = (38, 42, 50)
        pygame.draw.rect(self.screen, col, b.rect, border_radius=6)
        tc = (20, 20, 20) if b.active() else (C["text"] if en else (95, 100, 110))
        self.draw_text(b.text(), self.f_m if len(b.text()) < 40 else self.f_s, tc, b.rect.center, "center")

    # ------------------------------------------------------------------ misc state helpers
    def quit(self) -> None:
        self.running = False

    def toast(self, text: str, seconds: float = 2.5) -> None:
        self.toast_text, self.toast_until = text, pygame.time.get_ticks() / 1000 + seconds

    def team(self, side: str):
        st = self.ctrl.state
        return st.home_team if side == "home" else st.away_team

    def my_team(self):
        return self.team(self.cur)

    def all_players(self):
        st = self.ctrl.state
        return st.home_team.players + st.away_team.players

    def player(self, pid: str):
        return next((p for p in self.all_players() if p.id == pid), None)

    def pname(self, pid: str) -> str:
        p = self.player(pid)
        return f"{p.name} ({p.position})" if p else pid

    def side_of(self, pid: str) -> str:
        return "home" if pid.startswith("home") else "away"

    # ------------------------------------------------------------------ match flow
    def new_match(self, kind: str) -> None:
        self.kind = kind
        self.humans = {"bot": ["home"], "hotseat": ["home", "away"], "watch": []}[kind]
        home = create_team("home", "Red Dragons FC", "possession")
        away = create_team("away", "Blue Knights FC", "balanced")
        self.ctrl = MatchController()
        seed = random.randrange(10**6)
        self.ctrl.start(home, away, seed=seed)
        self.rng = random.Random(seed + 1)
        self.shown_score = (0, 0)
        self.min_from = self.min_to = 0
        self.log = [(f"Match start  (seed {seed})", C["dim"])]
        self.anim = None
        self.begin_step()

    def begin_step(self) -> None:
        st = self.ctrl.state
        phase = st.game_phase
        if phase == GamePhase.FULL_TIME:
            self.mode = "fulltime"
            return
        self.pending = {}
        if phase == GamePhase.KICKOFF:
            self.resolve()
            return
        self.prompt = self.ctrl.current_prompt() if phase != GamePhase.PLAYING else None
        self.queue = list(self.humans)
        self.next_manager()

    def next_manager(self) -> None:
        if not self.queue:
            self.resolve()
            return
        self.cur = self.queue.pop(0)
        self.orders, self.selected, self.action = [], None, None
        if len(self.humans) > 1:
            self.mode = "handoff"
        else:
            self.enter_plan()

    def enter_plan(self) -> None:
        if self.ctrl.state.game_phase == GamePhase.PLAYING:
            self.mode = "plan"
        else:
            self.fields = self.make_fields(self.cur)
            self.mode = "setpiece"

    def submit_current(self) -> None:
        if self.mode == "plan":
            self.pending[self.cur] = TeamOrders(tactic=self.my_team().tactic, orders=list(self.orders))
        elif self.mode == "setpiece":
            self.pending[self.cur] = self.build_choice(self.cur)
        self.next_manager()

    def resolve(self) -> None:
        ctrl, st = self.ctrl, self.ctrl.state
        phase = st.game_phase
        pre = self.capture()
        m_before = st.match_minute
        h, a = self.pending.get("home"), self.pending.get("away")
        try:
            if phase == GamePhase.PLAYING:
                h = h or bot_orders(st.home_team, st, self.rng)
                a = a or bot_orders(st.away_team, st, self.rng)
                res = ctrl.submit_turn(h, a)
                frames = [Frame(dict(s.player_positions), s.ball_pos, s.carrier_id) for s in res.snapshots]
                events = [(min(e.tick, max(len(frames) - 1, 0)), e) for e in res.event_log]
                spf = 0.16
            else:
                res = ctrl.submit_setpiece(h, a)
                post = Frame(dict(res.player_positions), res.ball_pos, ctrl.state.ball.carrier_id)
                frames = [pre, post]
                events = [(1, e) for e in res.events]
                spf = 1.1
        except Exception as exc:                       # bad choice: fall back to engine defaults
            self.toast(f"Engine rejected the choice ({exc}); using defaults")
            self.pending = {}
            if phase == GamePhase.PLAYING:
                res = ctrl.submit_turn(None, None)
                frames = [Frame(dict(s.player_positions), s.ball_pos, s.carrier_id) for s in res.snapshots]
                events = [(min(e.tick, max(len(frames) - 1, 0)), e) for e in res.event_log]
                spf = 0.16
            else:
                res = ctrl.submit_setpiece(None, None)
                frames = [pre, Frame(dict(res.player_positions), res.ball_pos, ctrl.state.ball.carrier_id)]
                events = [(1, e) for e in res.events]
                spf = 1.1
        if not frames:
            frames = [pre]
        events.sort(key=lambda t: t[0])
        self.min_from, self.min_to = m_before, st.match_minute
        self.anim = {"frames": frames, "events": events, "t": 0.0, "spf": spf, "shown": 0}
        self.mode = "anim"

    def capture(self) -> Frame:
        st = self.ctrl.state
        return Frame({p.id: p.pos for p in self.all_players()}, st.ball.pos, st.ball.carrier_id)

    def skip_anim(self) -> None:
        if self.anim:
            self.anim["t"] = 1e9

    def finish_anim(self) -> None:
        a = self.anim
        for _, e in a["events"][a["shown"]:]:
            self.show_event(e)
        self.anim = None
        self.shown_score = self.ctrl.state.score
        self.begin_step()

    def show_event(self, e: Event) -> None:
        if e.type not in LOG_EVENTS:
            return
        text, color = LOG_EVENTS[e.type]
        minute = e.details.get("minute", self.ctrl.state.match_minute)
        who = self.pname(e.player_ids[0]) if e.player_ids else ""
        if e.type == EventType.GOAL:
            side = e.details.get("team_id") or (self.side_of(e.player_ids[0]) if e.player_ids else "home")
            hs, as_ = self.shown_score
            self.shown_score = (hs + 1, as_) if side == "home" else (hs, as_ + 1)
            tname = self.team(side).name
            self.banner, self.banner_until = f"GOAL!  {tname}", pygame.time.get_ticks() / 1000 + 2.2
            color = color
            line = f"{minute}'  GOAL! {who} scores for {tname}"
        elif e.type in (EventType.HALF_TIME, EventType.FULL_TIME):
            line = f"{minute}'  {text}"
        elif e.type == EventType.ORDER_REJECTED:
            kind = str(e.details.get("order", "")).replace("_", " ").lower()
            line = f"{minute}'  Order rejected - {who} {kind}: {e.details.get('reason', 'invalid')}"
            self.toast(f"Order rejected: {e.details.get('reason', 'invalid')}")
        elif e.type == EventType.BALL_OUT:
            st = self.ctrl.state
            label = {"throw_in": "Throw-in", "corner": "Corner", "goal_kick": "Goal kick"}.get(st.restart_reason or "")
            if label and st.restart_team_id:
                line = f"{minute}'  Ball out of play - {label} to {self.team(st.restart_team_id).name}"
                color = C["accent"]
            else:
                line = f"{minute}'  Ball out of play"
        else:
            if e.type == EventType.PASS_COMPLETED and not who:
                return
            line = f"{minute}'  {who} {text}".strip() if who else f"{minute}'  {text}"
        if color is None and e.player_ids:
            color = TEAM_COLOR[self.side_of(e.player_ids[0])]
        self.log.append((line, color or C["text"]))
        self.log = self.log[-300:]

    # ------------------------------------------------------------------ planning (open play)
    def own_carrier(self) -> bool:
        cid = self.ctrl.state.ball.carrier_id
        return bool(cid) and self.side_of(cid) == self.cur

    def opp_carrier(self) -> bool:
        cid = self.ctrl.state.ball.carrier_id
        return bool(cid) and self.side_of(cid) != self.cur

    def in_shoot_range(self, pid: str) -> bool:
        p = self.player(pid)
        return shot_distance(p.pos, attacking_goal_x(self.ctrl.state, self.cur)) <= cfg.SHOOT_MAX_RANGE

    def action_enabled(self, ot: OrderType) -> bool:
        if self.mode != "plan" or not self.selected:
            return False
        is_carrier = self.ctrl.state.ball.carrier_id == self.selected
        if ot in (OrderType.SHORT_PASS, OrderType.LONG_PASS, OrderType.DRIBBLE):
            return is_carrier
        if ot == OrderType.SHOOT:
            return is_carrier and self.in_shoot_range(self.selected)
        if ot == OrderType.TACKLE:
            return self.opp_carrier()
        return not is_carrier                       # RUN

    def choose_action(self, ot: OrderType) -> None:
        if not self.action_enabled(ot):
            return
        if ot in (OrderType.TACKLE, OrderType.SHOOT):
            self.add_order(Order(player_id=self.selected, type=ot))
            self.action = None
        else:
            self.action = ot

    def add_order(self, order: Order) -> None:
        existing = [i for i, o in enumerate(self.orders) if o.player_id == order.player_id]
        if existing:
            self.orders[existing[0]] = order
        elif len(self.orders) >= 3:
            self.toast("Maximum 3 orders per turn")
            return
        else:
            self.orders.append(order)

    def remove_order(self, i: int) -> None:
        if i < len(self.orders):
            self.orders.pop(i)

    def cycle_tactic(self) -> None:
        names = list(cfg.TACTICS.keys())
        t = self.my_team()
        t.tactic = names[(names.index(t.tactic) + 1) % len(names)] if t.tactic in names else names[0]

    def describe(self, o: Order) -> str:
        who = self.player(o.player_id).name
        label = dict(ACTIONS)[o.type]
        if o.target_player_id:
            return f"{who}: {label} -> {self.player(o.target_player_id).name}"
        return f"{who}: {label}"

    def nearest_player(self, pos: tuple[int, int], side: str | None, radius: int = 16, exclude: str | None = None):
        best, bd = None, radius
        frame = self.current_positions()
        for p in self.all_players():
            if (side and self.side_of(p.id) != side) or p.id == exclude:
                continue
            sp = to_screen(frame.get(p.id, p.pos))
            d = math.hypot(sp[0] - pos[0], sp[1] - pos[1])
            if d <= bd:
                best, bd = p, d
        return best

    def pitch_click(self, pos: tuple[int, int], button: int) -> None:
        if self.mode != "plan":
            return
        if button == 3:
            if self.action is not None:
                self.action = None
            else:
                self.selected = None
            return
        ot = self.action
        m = int(OUT_AIM_M * S) if ot in (OrderType.RUN, OrderType.DRIBBLE) else 0
        if not pygame.Rect(PX, PY, PW, PH).inflate(2 * m, 2 * m).collidepoint(pos):
            return
        if ot in (OrderType.SHORT_PASS, OrderType.LONG_PASS):
            mate = self.nearest_player(pos, self.cur, exclude=self.selected)
            if mate:
                self.add_order(Order(self.selected, ot, target_player_id=mate.id))
            else:
                self.add_order(Order(self.selected, ot, target_pos=to_pitch(*pos)))
            self.action = None
        elif ot in (OrderType.RUN, OrderType.DRIBBLE):
            # Dribbling past a line takes the ball out of play (throw-in / corner / goal kick).
            self.add_order(Order(self.selected, ot, target_pos=to_pitch(*pos, margin=OUT_AIM_M)))
            self.action = None
        else:
            p = self.nearest_player(pos, self.cur)
            self.selected = p.id if p else None

    # ------------------------------------------------------------------ set-piece choices
    def make_fields(self, side: str) -> list[Field]:
        p = self.prompt
        team = self.team(side)
        is_atk = side == p.attacking_team_id
        everyone = [(pl.id, f"{pl.name} ({pl.position})") for pl in team.players]
        outfield = [(pl.id, f"{pl.name} ({pl.position})") for pl in team.players if pl.position.upper() != "GK"]
        takers = [(i, t) for i, t in everyone if i in p.legal_takers] or everyone
        yn = lambda: [(False, "No"), (True, "Yes")]
        opts = lambda vals: [(v, v.replace("_", " ").title()) for v in vals]
        ph = p.phase
        F = Field
        if ph == GamePhase.THROW_IN:
            return ([F("taker", "Taker", takers), F("target", "Throw to", everyone), F("long", "Long throw", yn())]
                    if is_atk else [F("marking", "Marking", opts(["tight", "loose"]))])
        if ph == GamePhase.GOAL_KICK:
            return ([F("kind", "Kind", opts(p.legal_options["kinds"])), F("zone", "Zone (long)", opts(p.legal_options["zones"])),
                     F("target", "Target (target player)", outfield)]
                    if is_atk else [F("press", "Press high", yn())])
        if ph == GamePhase.CORNER:
            return ([F("taker", "Taker", outfield), F("delivery", "Delivery", opts(p.legal_options["deliveries"]))]
                    if is_atk else [F("marking", "Marking", opts(p.legal_options["markings"])), F("near", "Near-post man", [(True, "Yes"), (False, "No")])])
        if ph == GamePhase.FREE_KICK:
            if is_atk:
                return [F("taker", "Taker", outfield), F("kind", "Kind", opts(p.legal_options["kinds"])),
                        F("target", "Short pass to", everyone), F("delivery", "Cross to", opts(["NEAR_POST", "FAR_POST"]))]
            wall = [(n, str(n)) for n in range(p.legal_options["max_wall"] + 1)]
            return [F("wall", "Wall size", wall, index=min(p.legal_options["suggested_wall"], len(wall) - 1)),
                    F("keeper", "Keeper dives", opts(["LEFT", "CENTRE", "RIGHT"]), index=1)]
        if ph == GamePhase.PENALTY:
            return ([F("taker", "Shooter", outfield), F("dir", "Direction", opts(p.legal_options["directions"]), index=1),
                     F("power", "Power", opts(p.legal_options["powers"]))]
                    if is_atk else [F("dive", "Keeper dives", opts(p.legal_options["dives"]), index=1)])
        return []

    def build_choice(self, side: str) -> Any:
        p, st = self.prompt, self.ctrl.state
        is_atk = side == p.attacking_team_id
        f = {x.key: x.value for x in self.fields}
        team = self.team(side)
        ph = p.phase
        if ph == GamePhase.THROW_IN:
            if is_atk:
                tgt = f["target"] if f["target"] != f["taker"] else next(pl.id for pl in team.players if pl.id != f["taker"])
                return ThrowInAttackChoice(taker_id=f["taker"], target_player_id=tgt, long_throw=f["long"])
            return ThrowInDefendChoice(marking=f["marking"])
        if ph == GamePhase.GOAL_KICK:
            if is_atk:
                return GoalKickAttackChoice(kind=f["kind"], target_player_id=f["target"] if f["kind"] == "target_player" else None, zone=f["zone"])
            return GoalKickDefendChoice(press_high=f["press"])
        if ph == GamePhase.CORNER:
            if is_atk:
                cands = sorted((pl for pl in team.players if pl.position.upper() != "GK" and pl.id != f["taker"]),
                               key=lambda pl: -pl.aerial)
                return CornerAttackChoice(taker_id=f["taker"], delivery=f["delivery"], box_runners=[pl.id for pl in cands[:4]])
            return CornerDefendChoice(marking=f["marking"], near_post_man=f["near"])
        if ph == GamePhase.FREE_KICK:
            if is_atk:
                kind = f["kind"]
                tgt = f["target"] if f["target"] != f["taker"] else next(pl.id for pl in team.players if pl.id != f["taker"])
                return FreeKickAttackChoice(taker_id=f["taker"], kind=kind,
                                            target_player_id=tgt if kind == "SHORT_PASS" else None,
                                            delivery=f["delivery"] if kind == "CROSS_TO_BOX" else None)
            return FreeKickDefendChoice(wall_size=f["wall"], keeper_side=f["keeper"])
        if ph == GamePhase.PENALTY:
            if is_atk:
                return PenaltyAttackChoice(shooter_id=f["taker"], direction=f["dir"], power=f["power"])
            return PenaltyDefendChoice(dive=f["dive"])
        return default_choice(ph, st, side)

    # ------------------------------------------------------------------ per-frame state
    def current_positions(self) -> dict[str, Vec2]:
        if self.anim and self.mode == "anim":
            return self.interp()[0]
        return {p.id: p.pos for p in self.all_players()} if self.ctrl else {}

    def interp(self) -> tuple[dict[str, Vec2], Vec2, str | None]:
        a = self.anim
        fr = a["frames"]
        f = a["t"] / a["spf"]
        i = min(int(f), len(fr) - 1)
        j = min(i + 1, len(fr) - 1)
        u = min(max(f - i, 0.0), 1.0) if i != j else 0.0
        pos = {k: lerp_v(v, fr[j].pos.get(k, v), u) for k, v in fr[i].pos.items()}
        return pos, lerp_v(fr[i].ball, fr[j].ball, u), (fr[i].carrier if u < 0.5 else fr[j].carrier)

    def update(self, dt: float) -> None:
        if self.mode == "anim" and self.anim:
            a = self.anim
            a["t"] += dt * self.speed
            idx = int(a["t"] / a["spf"])
            while a["shown"] < len(a["events"]) and a["events"][a["shown"]][0] <= idx:
                self.show_event(a["events"][a["shown"]][1])
                a["shown"] += 1
            if a["t"] >= (len(a["frames"]) - 1) * a["spf"] + 0.25:
                self.finish_anim()

    # ------------------------------------------------------------------ drawing
    def draw(self) -> None:
        self.screen.fill(C["bg"])
        if self.mode == "menu":
            self.draw_menu()
        else:
            self.draw_match()
        mouse = pygame.mouse.get_pos()
        for b in self.buttons:
            if b.visible():
                self.draw_button(b, mouse)
        if self.toast_text and pygame.time.get_ticks() / 1000 < self.toast_until:
            r = pygame.Rect(0, 0, 520, 36)
            r.center = (W // 2, H - 24)
            pygame.draw.rect(self.screen, (120, 50, 50), r, border_radius=8)
            self.draw_text(self.toast_text, self.f_m, C["text"], r.center, "center")
        pygame.display.flip()

    def draw_menu(self) -> None:
        self.draw_text("FOOTBALL MANAGER 101", self.f_xl, C["text"], (W // 2, 170), "center")
        self.draw_text("Turn-based tactical football  -  give up to 3 orders per 10-second turn", self.f_m, C["dim"], (W // 2, 230), "center")
        self.draw_text("Click a player, pick an action, click the pitch.  Enter submits.  Space skips replays.", self.f_m, C["dim"], (W // 2, 262), "center")

    def draw_match(self) -> None:
        st = self.ctrl.state
        self.draw_scoreboard()
        # goals + pitch
        for side in (0, 1):
            x = PX - 16 if side == 0 else PX + PW
            pygame.draw.rect(self.screen, C["line"], (x, PY + PH // 2 - int(3.66 * S), 16, int(7.32 * S)), 2)
        self.screen.blit(self.pitch_surf, (PX, PY))
        left_is_home = st.home_attacks_positive_x
        lt, rt = (st.home_team, st.away_team) if left_is_home else (st.away_team, st.home_team)
        self.draw_text(f"{lt.name}  >", self.f_s, (255, 255, 255, 180), (PX + 10, PY + 6))
        self.draw_text(f"<  {rt.name}", self.f_s, (255, 255, 255, 180), (PX + PW - 10, PY + 6), "topright")

        if st.restart_pos is not None and st.game_phase not in (GamePhase.PLAYING, GamePhase.FULL_TIME) and self.mode != "anim":
            pygame.draw.circle(self.screen, C["accent"], to_screen(st.restart_pos), 16, 2)

        if self.mode == "anim" and self.anim:
            pos, ball, carrier = self.interp()
        else:
            pos = {p.id: p.pos for p in self.all_players()}
            ball, carrier = st.ball.pos, st.ball.carrier_id

        if self.mode == "plan":
            self.draw_order_arrows(pos)
        self.draw_players(pos, carrier)
        bx, by = to_screen(ball)
        pygame.draw.circle(self.screen, (0, 0, 0), (bx + 1, by + 2), 6)
        pygame.draw.circle(self.screen, (255, 255, 255), (bx, by), 5)
        pygame.draw.circle(self.screen, (30, 30, 30), (bx, by), 5, 1)

        self.draw_bottom()
        self.draw_right_panel()
        if self.banner and pygame.time.get_ticks() / 1000 < self.banner_until:
            s = self.f_xl.render(self.banner, True, (255, 215, 0))
            r = s.get_rect(center=(PX + PW // 2, PY + PH // 2))
            pygame.draw.rect(self.screen, (0, 0, 0), r.inflate(50, 26), border_radius=12)
            self.screen.blit(s, r)
        if self.mode == "handoff":
            self.draw_handoff()
        if self.mode == "fulltime":
            self.draw_fulltime()

    def draw_scoreboard(self) -> None:
        st = self.ctrl.state
        pygame.draw.rect(self.screen, C["panel"], (0, 0, W, 76))
        hs, as_ = self.shown_score
        self.draw_text(st.home_team.name, self.f_n, C["home"], (W // 2 - 250, 38), "midright")
        self.draw_text(f"{hs}  -  {as_}", self.f_xl, C["text"], (W // 2 - 40, 38), "center")
        self.draw_text(st.away_team.name, self.f_n, C["away"], (W // 2 + 150, 38), "midleft")
        if self.mode == "anim" and self.anim:
            n = max(len(self.anim["frames"]) - 1, 1)
            frac = min(self.anim["t"] / (n * self.anim["spf"]), 1.0)
            minute = round(self.min_from + (self.min_to - self.min_from) * frac)
        else:
            minute = st.match_minute
        self.draw_text(f"{minute}'  -  {'1st' if st.half == 1 else '2nd'} half", self.f_b, C["accent"], (24, 20))
        self.draw_text(PHASE_NAME.get(st.game_phase, ""), self.f_m, C["dim"], (24, 46))

    def draw_players(self, pos: dict[str, Vec2], carrier: str | None) -> None:
        st = self.ctrl.state
        t = pygame.time.get_ticks() / 1000
        hover = self.nearest_player(pygame.mouse.get_pos(), None, 14)
        for p in self.all_players():
            sx, sy = to_screen(pos.get(p.id, p.pos))
            side = self.side_of(p.id)
            gk = p.position.upper() == "GK"
            col = C[("gk_" if gk else "") + side]
            out = p.id in st.red_cards
            if out:
                col = (90, 90, 90)
            pygame.draw.circle(self.screen, (0, 0, 0), (sx + 1, sy + 2), 11)
            pygame.draw.circle(self.screen, col, (sx, sy), 10)
            pygame.draw.circle(self.screen, (255, 255, 255), (sx, sy), 10, 1)
            self.draw_text(p.position[:3], self.f_s if len(p.position) > 2 else self.f_s, (255, 255, 255), (sx, sy), "center")
            w = int(20 * max(0.0, min(p.energy, 100.0)) / 100)
            pygame.draw.rect(self.screen, (20, 20, 20), (sx - 10, sy + 13, 20, 3))
            pygame.draw.rect(self.screen, C["good"] if p.energy > 40 else C["bad"], (sx - 10, sy + 13, w, 3))
            if p.id == carrier:
                pygame.draw.circle(self.screen, (255, 255, 255), (sx, sy), 15, 2)
            if p.id == self.selected and self.mode == "plan":
                pygame.draw.circle(self.screen, C["accent"], (sx, sy), 15 + int(2 * math.sin(t * 6)), 3)
            if hover and hover.id == p.id:
                self.draw_text(p.name, self.f_s, (255, 255, 255), (sx, sy - 20), "midbottom")

    def draw_order_arrows(self, pos: dict[str, Vec2]) -> None:
        def arrow(a, b, col):
            pygame.draw.line(self.screen, col, a, b, 3)
            ang = math.atan2(b[1] - a[1], b[0] - a[0])
            for d in (2.6, -2.6):
                pygame.draw.line(self.screen, col, b, (b[0] + 11 * math.cos(ang + d), b[1] + 11 * math.sin(ang + d)), 3)
        for o in self.orders:
            p = self.player(o.player_id)
            a = to_screen(pos.get(p.id, p.pos))
            col = ORDER_COLOR[o.type]
            if o.target_player_id:
                tp = self.player(o.target_player_id)
                arrow(a, to_screen(pos.get(tp.id, tp.pos)), col)
            elif o.target_pos:
                arrow(a, to_screen(o.target_pos), col)
            elif o.type == OrderType.SHOOT:
                arrow(a, to_screen(Vec2(attacking_goal_x(self.ctrl.state, self.cur), cfg.PITCH_HEIGHT / 2)), col)
            else:
                pygame.draw.circle(self.screen, col, a, 19, 3)
        if self.action and self.selected:
            p = self.player(self.selected)
            pygame.draw.line(self.screen, ORDER_COLOR[self.action], to_screen(pos.get(p.id, p.pos)), pygame.mouse.get_pos(), 1)

    def hint_text(self) -> str:
        st = self.ctrl.state
        if self.mode == "plan":
            who = self.my_team().name
            if self.action in (OrderType.SHORT_PASS, OrderType.LONG_PASS):
                return "Click a teammate to pass to (or an empty spot to pass into space).  Right-click cancels."
            if self.action in (OrderType.RUN, OrderType.DRIBBLE):
                return "Click the pitch to choose the destination.  Right-click cancels."
            if not self.selected:
                return f"{who}: click one of your players to select them. Orders given: {len(self.orders)}/3."
            sel = self.player(self.selected)
            extra = ""
            if st.ball.carrier_id == self.selected and not self.in_shoot_range(self.selected):
                extra = "  (too far from goal to shoot)"
            return f"{sel.name} ({sel.position}) selected - choose an action.{extra}"
        if self.mode == "setpiece":
            return "Click an option to cycle it (right-click goes back), then submit."
        if self.mode == "anim":
            return "Simulating...  Space or Skip to jump to the end."
        return ""

    def draw_bottom(self) -> None:
        self.draw_text(self.hint_text(), self.f_m, C["text"], (PX, 704))
        # legend
        y = 740
        for i, (ot, label) in enumerate(ACTIONS):
            x = PX + i * 142
            pygame.draw.line(self.screen, ORDER_COLOR[ot], (x, y + 8), (x + 22, y + 8), 3)
            self.draw_text(label.title(), self.f_s, C["dim"], (x + 28, y))
        self.draw_text("Ring around a player = has the ball.  Bar under a player = energy.", self.f_s, C["dim"], (PX, 765))

    def draw_right_panel(self) -> None:
        st = self.ctrl.state
        top = pygame.Rect(RX, PY - 6, RW, 356)
        self.panel(top)
        if self.mode == "plan":
            team = self.my_team()
            self.draw_text(f"Orders - {team.name}", self.f_b, TEAM_COLOR[self.cur], (RX + 12, PY + 2))
            for i in range(3):
                r = pygame.Rect(RX + 12, 170 + i * 40, RW - 56, 28)
                pygame.draw.rect(self.screen, C["panel2"], r, border_radius=5)
                if i < len(self.orders):
                    o = self.orders[i]
                    pygame.draw.rect(self.screen, ORDER_COLOR[o.type], (r.x, r.y, 5, r.h), border_radius=3)
                    self.draw_text(self.describe(o), self.f_s, C["text"], (r.x + 12, r.centery), "midleft")
                else:
                    self.draw_text(f"Order {i + 1}: empty", self.f_s, (110, 118, 130), (r.x + 12, r.centery), "midleft")
            for k, part in enumerate(wrap("Pass / dribble / shoot: ball carrier only.  Tackle: only when the opponent has the ball.",
                                          self.f_s, RW - 24)):
                self.draw_text(part, self.f_s, C["dim"], (RX + 12, 288 + k * 15))
        elif self.mode == "setpiece":
            p = self.prompt
            role = "ATTACKING" if self.cur == p.attacking_team_id else "DEFENDING"
            self.draw_text(f"{PHASE_NAME[p.phase]} - {self.my_team().name}", self.f_b, TEAM_COLOR[self.cur], (RX + 12, PY + 2))
            self.draw_text(role, self.f_s, C["dim"], (RX + 12, 126))
            self.field_rects = []
            for i, fld in enumerate(self.fields):
                r = pygame.Rect(RX + 12, 148 + i * 36, RW - 24, 30)
                self.field_rects.append(r)
                pygame.draw.rect(self.screen, C["panel2"], r, border_radius=5)
                self.draw_text(fld.label, self.f_s, C["dim"], (r.x + 10, r.centery), "midleft")
                self.draw_text(f"<  {fld.text}  >", self.f_m, C["text"], (r.right - 10, r.centery), "midright")
        else:
            self.draw_text("Match stats", self.f_b, C["accent"], (RX + 12, PY + 2))
            s = self.ctrl.match_log.summary()
            rows = [("Possession", f"{s['possession_pct']['home']}%", f"{s['possession_pct']['away']}%"),
                    ("Shots", s["shots"]["home"], s["shots"]["away"]), ("Fouls", s["fouls"]["home"], s["fouls"]["away"]),
                    ("Yellow cards", s["yellow_cards"]["home"], s["yellow_cards"]["away"]),
                    ("Red cards", s["red_cards"]["home"], s["red_cards"]["away"])]
            for i, (lab, h, a) in enumerate(rows):
                y = 140 + i * 32
                self.draw_text(str(h), self.f_b, C["home"], (RX + 40, y), "midtop")
                self.draw_text(lab, self.f_m, C["dim"], (RX + RW // 2, y), "midtop")
                self.draw_text(str(a), self.f_b, C["away"], (RX + RW - 40, y), "midtop")

        # player card
        card = pygame.Rect(RX, PY + 360, RW, 140)
        self.panel(card)
        pid = self.selected if self.mode == "plan" and self.selected else None
        hv = self.nearest_player(pygame.mouse.get_pos(), None, 14)
        p = self.player(pid) if pid else (hv if hv else None)
        if p is None:
            self.draw_text("Hover a player for details", self.f_s, C["dim"], card.center, "center")
        else:
            self.draw_text(f"{p.name}  ({p.position})", self.f_b, TEAM_COLOR[self.side_of(p.id)], (card.x + 12, card.y + 8))
            self.draw_text(f"Energy {p.energy:.0f}", self.f_s, C["dim"], (card.right - 12, card.y + 12), "topright")
            skills = ["speed", "passing", "dribbling", "tackling", "finishing", "positioning", "stamina", "strength"]
            for i, k in enumerate(skills):
                cx, cy = card.x + 12 + (i // 4) * 174, card.y + 38 + (i % 4) * 24
                self.draw_text(k.title(), self.f_s, C["dim"], (cx, cy))
                pygame.draw.rect(self.screen, (24, 28, 36), (cx + 74, cy + 4, 70, 8), border_radius=3)
                pygame.draw.rect(self.screen, C["accent"], (cx + 74, cy + 4, int(70 * getattr(p, k) / 100), 8), border_radius=3)

        # log
        lg = pygame.Rect(RX, PY + 506, RW, H - (PY + 506) - 12)
        self.panel(lg)
        self.draw_text("Commentary", self.f_b, C["accent"], (lg.x + 12, lg.y + 6))
        lines: list[tuple[str, tuple[int, int, int]]] = []
        for text, col in self.log[-40:]:
            for k, part in enumerate(wrap(text, self.f_s, RW - 28)):
                lines.append((("   " if k else "") + part, col))
        room = (lg.h - 34) // 16
        for i, (text, col) in enumerate(lines[-room:]):
            self.draw_text(text, self.f_s, col, (lg.x + 12, lg.y + 30 + i * 16))

    def draw_handoff(self) -> None:
        shade = pygame.Surface((W, H), pygame.SRCALPHA)
        shade.fill((10, 12, 18, 235))
        self.screen.blit(shade, (0, 0))
        team = self.my_team()
        self.draw_text("Pass the controls to", self.f_m, C["dim"], (W // 2, 300), "center")
        self.draw_text(team.name, self.f_xl, TEAM_COLOR[self.cur], (W // 2, 360), "center")
        what = "orders for the next turn" if self.ctrl.state.game_phase == GamePhase.PLAYING else PHASE_NAME[self.ctrl.state.game_phase]
        self.draw_text(f"Manager choices: {what}", self.f_m, C["dim"], (W // 2, 410), "center")

    def draw_fulltime(self) -> None:
        shade = pygame.Surface((W, H), pygame.SRCALPHA)
        shade.fill((10, 12, 18, 225))
        self.screen.blit(shade, (0, 0))
        st = self.ctrl.state
        s = self.ctrl.match_log.summary()
        self.draw_text("FULL TIME", self.f_xl, C["accent"], (W // 2, 150), "center")
        self.draw_text(f"{st.home_team.name}   {st.score[0]} - {st.score[1]}   {st.away_team.name}", self.f_l, C["text"], (W // 2, 225), "center")
        rows = [("Possession", f"{s['possession_pct']['home']}%", f"{s['possession_pct']['away']}%"),
                ("Shots", s["shots"]["home"], s["shots"]["away"]), ("Fouls", s["fouls"]["home"], s["fouls"]["away"]),
                ("Yellow cards", s["yellow_cards"]["home"], s["yellow_cards"]["away"]),
                ("Red cards", s["red_cards"]["home"], s["red_cards"]["away"])]
        for i, (lab, h, a) in enumerate(rows):
            y = 300 + i * 50
            self.draw_text(str(h), self.f_l, C["home"], (W // 2 - 200, y), "midtop")
            self.draw_text(lab, self.f_b, C["dim"], (W // 2, y + 6), "midtop")
            self.draw_text(str(a), self.f_l, C["away"], (W // 2 + 200, y), "midtop")

    # ------------------------------------------------------------------ events / loop
    def on_click(self, pos: tuple[int, int], button: int) -> None:
        if button == 1:
            for b in reversed(self.buttons):
                if b.visible() and b.enabled() and b.rect.collidepoint(pos):
                    b.cb()
                    return
        if self.mode == "setpiece":
            for fld, r in zip(self.fields, self.field_rects):
                if r.collidepoint(pos):
                    fld.step(-1 if button == 3 else 1)
                    return
        elif self.mode == "plan":
            self.pitch_click(pos, button)

    def on_key(self, key: int) -> None:
        if key == pygame.K_ESCAPE:
            if self.mode == "plan" and (self.action or self.selected):
                self.action = self.selected = None
            else:
                self.quit() if self.mode == "menu" else setattr(self, "mode", "menu")
        elif key in (pygame.K_RETURN, pygame.K_KP_ENTER) and self.mode in ("plan", "setpiece"):
            self.submit_current()
        elif key == pygame.K_SPACE:
            if self.mode == "anim":
                self.skip_anim()
            elif self.mode == "handoff":
                self.enter_plan()
        elif key == pygame.K_1:
            self.speed = 0.6
        elif key == pygame.K_2:
            self.speed = 1.0
        elif key == pygame.K_3:
            self.speed = 2.5
        elif key == pygame.K_t and self.mode == "plan":
            self.cycle_tactic()
        elif pygame.K_F1 <= key <= pygame.K_F6 and self.mode == "plan":
            self.choose_action(ACTIONS[key - pygame.K_F1][0])

    def run(self) -> None:
        while self.running:
            dt = self.clock.tick(60) / 1000.0
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    self.running = False
                elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button in (1, 3):
                    self.on_click(ev.pos, ev.button)
                elif ev.type == pygame.KEYDOWN:
                    self.on_key(ev.key)
            if self.ctrl is not None and self.mode != "menu":
                self.update(dt)
            self.draw()
        pygame.quit()


def main() -> None:
    App().run()


if __name__ == "__main__":
    main()
