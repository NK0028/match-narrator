"""Facts from a broadcast's own commentary: teams, names, goals, score, "in our own words"."""
from __future__ import annotations

from commentator.generation.guard import violations
from commentator.live.broadcast import Segment, copies, extract, map_kits
from commentator.live.director import Director
from commentator.schema import Event

# An invented commentary track (Whisper-style: misspellings, shouts, replays, a recap).
TRACK = [
    (2, "Brazil against Japan on a warm night here."),
    (9, "Japan will need to be brave against this Brazil side."),
    (30, "Vinicius Junior on the left for Brazil."),
    (40, "Kubo!"),
    (44, "Takefusa Kubo, quick feet from the Japan man."),
    (70, "Vinicius!"),
    (73, "Oh, he's done it! A lovely finish."),
    (90, "Replay shows Vinicious cutting inside, what a goal that is."),
    (130, "Kubo for the equaliser!"),
    (132, "And Japan score!"),
    (150, "Hold on, after review it has been ruled out for offside."),
    (200, "Brazil still looking for another goal."),
    (230, "Big chance, Kubo goes wide."),
    (260, "What a save by Alisson!"),
    (262, "Alisson keeping Brazil in front."),
    (300, "Raphinha!"),
    (302, "Smashes it in! Brazil make it two nil."),
    (330, "The yellow card is out for a late challenge."),
    (380, "Full time, Brazil two, Japan nil."),
    (385, "Vinicius and Raphinha on the score sheet, a goal for each of them."),
]
SEGS = [Segment(t, t + 2.5, x) for t, x in TRACK]


def test_teams_names_and_player_teams():
    f = extract(SEGS)
    assert f.teams == ["Brazil", "Japan"]
    names = set(f.names.values())
    assert {"Vinicius Junior", "Takefusa Kubo", "Raphinha", "Alisson"} <= names
    assert f.names["Vinicious"] == "Vinicius Junior"  # Whisper's misspelling grouped
    assert f.player_team["Kubo"] == "Japan" and f.player_team["Junior"] == "Brazil"


def test_goals_scorers_disallowed_and_score():
    f = extract(SEGS)
    real = [g for g in f.goals if g.disallowed_t is None]
    assert [(round(g.t), g.player, g.team) for g in real] == [(70, "Vinicius Junior", "Brazil"),
                                                              (300, "Raphinha", "Brazil")]
    ruled_out = [g for g in f.goals if g.disallowed_t is not None]
    assert len(ruled_out) == 1 and ruled_out[0].team == "Japan" and ruled_out[0].disallowed_t == 150
    # "still looking for another goal" and the full-time recap are not goals
    assert len(f.goals) == 3
    assert f.score_at(100) == {"Brazil": 1, "Japan": 0}
    assert f.score_at(140) == {"Brazil": 1, "Japan": 1}  # until the review
    assert f.score_at(400) == {"Brazil": 2, "Japan": 0}
    ft = next(e for e in f.events if e.event == "full_time")
    assert ft.meta["score"] == "2-0"
    kinds = {e.event for e in f.events}
    assert {"intro", "goal", "disallowed", "chance", "save", "card", "player"} <= kinds


def test_lines_are_grounded_and_in_our_own_words():
    f = extract(SEGS)
    d = Director(copy_check=lambda text, t: copies(text, SEGS, t))
    for e in f.events:
        text = d._template(e)
        assert not violations(text, e.facts()), (text, e.facts())
        assert not copies(text, SEGS, e.t), text
    goal = next(e for e in f.events if e.event == "goal")
    assert "Vinicius" in d._template(goal) or "Brazil" in d._template(goal)


def test_copy_check_rejects_broadcaster_wording():
    assert copies("Oh, he's done it! A lovely finish.", SEGS, 75)
    assert not copies("GOAL! Vinicius Junior scores for Brazil!", SEGS, 75)
    d = Director(copy_check=lambda text, t: "lovely" in text)
    ev = Event(event="goal", t=70, team="Brazil", player="Vinicius Junior",
               meta={"src": "broadcast", "score": "1-0", "leader": "Brazil"})
    assert "lovely" not in d._template(ev)


def test_kits_map_to_teams():
    assert map_kits(["white", "yellow"], ["Brazil", "Japan"]) == {"yellow": "Brazil", "white": "Japan"}
    assert map_kits(["red", "white"], ["Portugal", "Uzbekistan"]) == {"red": "Portugal", "white": "Uzbekistan"}
    assert map_kits(["green", "purple"], ["Brazil", "Japan"]) == {}  # no evidence: keep kit colours


def test_every_broadcast_template_passes_the_guard():
    from commentator.generation.templates import LIVE_TEMPLATES, _FIELD, render_live

    meta = {"src": "broadcast", "home": "Brazil", "away": "Japan", "home_goals": 2, "away_goals": 1,
            "score": "2-1", "leader": "Brazil", "opponent": "Japan"}
    for kind in ("intro", "goal", "disallowed", "save", "chance", "card", "red_card", "penalty", "corner",
                 "free_kick", "injury", "substitution", "player", "full_time", "half_time", "score", "celebration"):
        n = len(LIVE_TEMPLATES["en"][kind])
        for i in range(n * 3):
            ev = Event(event=kind, t=float(i), team="Brazil", player="Vinicius Junior", meta=meta)
            text = render_live(ev, i, seed=i)
            assert not _FIELD.search(text), text
            assert not violations(text, ev.facts()), (kind, text, violations(text, ev.facts()))
