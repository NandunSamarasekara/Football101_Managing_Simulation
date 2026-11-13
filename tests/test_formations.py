"""tests/test_formations.py — Tests for formation loading, validation, and coordinate conversion."""
from __future__ import annotations

import json
import pytest

from engine.formations import from_pitch, load_formation, place_team, to_pitch
from engine.models import Player, Team, Vec2
import engine.config as cfg


class TestFormationLoader:
    def test_load_valid_433(self):
        roles = load_formation("4-3-3")
        assert len(roles) == 11
        gk_roles = [r for r in roles if r.position == "GK"]
        assert len(gk_roles) == 1
        assert gk_roles[0].id == "gk"

    def test_broken_file_ten_roles_raises(self, tmp_path, monkeypatch):
        broken = {"name": "broken", "roles": [{"id": f"r{i}", "position": "CB" if i else "GK", "anchor": [0.1, 0.5], "attack_offset": [0,0], "defence_offset": [0,0], "ball_shift": [0,0], "press_radius_m": 5, "max_roam_m": 20} for i in range(10)]}
        f = tmp_path / "broken.json"
        f.write_text(json.dumps(broken), encoding="utf-8")
        monkeypatch.setattr("engine.formations._FORMATIONS_DIR", tmp_path)
        with pytest.raises(ValueError, match="must have exactly 11 roles"):
            load_formation("broken")

    def test_broken_file_two_gks_raises(self, tmp_path, monkeypatch):
        broken = {"name": "broken", "roles": [{"id": f"r{i}", "position": "GK" if i < 2 else "CB", "anchor": [0.1, 0.5], "attack_offset": [0,0], "defence_offset": [0,0], "ball_shift": [0,0], "press_radius_m": 5, "max_roam_m": 20} for i in range(11)]}
        f = tmp_path / "broken.json"
        f.write_text(json.dumps(broken), encoding="utf-8")
        monkeypatch.setattr("engine.formations._FORMATIONS_DIR", tmp_path)
        with pytest.raises(ValueError, match="must have exactly 1 GK"):
            load_formation("broken")

    def test_broken_file_duplicate_ids_raises(self, tmp_path, monkeypatch):
        broken = {"name": "broken", "roles": [{"id": "dup" if i < 2 else f"r{i}", "position": "GK" if i == 0 else "CB", "anchor": [0.1, 0.5], "attack_offset": [0,0], "defence_offset": [0,0], "ball_shift": [0,0], "press_radius_m": 5, "max_roam_m": 20} for i in range(11)]}
        f = tmp_path / "broken.json"
        f.write_text(json.dumps(broken), encoding="utf-8")
        monkeypatch.setattr("engine.formations._FORMATIONS_DIR", tmp_path)
        with pytest.raises(ValueError, match="duplicate role ids"):
            load_formation("broken")


class TestCoordinateConversion:
    def test_round_trip_home(self):
        local = Vec2(0.35, 0.65)
        pitch = to_pitch(local, "home")
        recovered = from_pitch(pitch, "home")
        assert recovered.x == pytest.approx(local.x)
        assert recovered.y == pytest.approx(local.y)

    def test_round_trip_away(self):
        local = Vec2(0.20, 0.80)
        pitch = to_pitch(local, "away")
        recovered = from_pitch(pitch, "away")
        assert recovered.x == pytest.approx(local.x)
        assert recovered.y == pytest.approx(local.y)

    def test_away_lb_on_opposite_pitch_side_from_home_lb(self):
        roles = load_formation("4-3-3")
        lb_role = next(r for r in roles if r.id == "lb")

        home_lb_pitch = to_pitch(lb_role.anchor, "home")
        away_lb_pitch = to_pitch(lb_role.anchor, "away")

        # Home attacks towards +x, away towards -x
        # Home LB is near home goal (small x) and home left (small y)
        assert home_lb_pitch.x < cfg.PITCH_WIDTH / 2.0
        assert home_lb_pitch.y < cfg.PITCH_HEIGHT / 2.0

        # Away LB is near away goal (large x) and away left (which is large y in pitch coords)
        assert away_lb_pitch.x > cfg.PITCH_WIDTH / 2.0
        assert away_lb_pitch.y > cfg.PITCH_HEIGHT / 2.0
        assert away_lb_pitch.x == pytest.approx(cfg.PITCH_WIDTH - home_lb_pitch.x)
        assert away_lb_pitch.y == pytest.approx(cfg.PITCH_HEIGHT - home_lb_pitch.y)

