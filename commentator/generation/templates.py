"""Template fast-path: no model call, near-zero latency, cannot hallucinate.

Several variants per event type; choice is deterministic per (event index, seed)
so a clip always renders the same track.
"""
from __future__ import annotations

import random

from ..schema import Event

TEMPLATES: dict[str, dict[str, list[str]]] = {
    "en": {
        "goal": [
            "GOAL! {player} finds the net for the {team} side!",
            "It's in! {player} scores for {team}!",
            "GOAL! What a moment for {team} — {player} with the finish!",
        ],
        "shot": [
            "{player} has a go — shot by the {team} team.",
            "{player} lets fly for {team}!",
            "A strike from {player}, {team} pushing forward.",
        ],
        "corner": [
            "Corner kick for the {team} side.",
            "{team} win a corner.",
            "It's behind — corner to {team}.",
        ],
        "card": [
            "The referee reaches for a yellow — {player} is booked.",
            "Yellow card, {player} of {team} goes into the book.",
        ],
        "red_card": [
            "Red card! {player} is sent off — {team} down to ten.",
            "Off he goes! A red card for {player}.",
        ],
        "kickoff": [
            "And we're under way — {team} get us started.",
            "Kick-off, {team} in possession.",
        ],
        "substitution": [
            "A change for {team}.",
            "Substitution for the {team} side.",
        ],
        "penalty": [
            "Penalty! The referee points to the spot for {team}!",
            "It's a penalty to {team}!",
        ],
        "offside": [
            "The flag is up — offside against {team}.",
            "Offside, {team} caught too far forward.",
        ],
        "foul": [
            "Foul given, the referee blows his whistle.",
            "Free kick awarded after a foul.",
        ],
        "free_kick": [
            "Free kick to {team}.",
            "{team} with a set piece here.",
        ],
        "clearance": ["Cleared away by {team}."],
        "throw_in": ["Throw-in to {team}."],
        "ball_out": ["The ball goes out of play."],
    },
    # Stretch goal: Urdu commentary (romanised Urdu would also work with English TTS).
    "ur": {
        "goal": ["گول! {player} نے {team} کے لیے گیند جال میں ڈال دی!", "یہ گول ہے! {team} کے لیے {player}!"],
        "shot": ["{player} کا زوردار شاٹ، {team} کی جانب سے!"],
        "corner": ["{team} کو کارنر مل گیا۔"],
        "card": ["ریفری نے پیلا کارڈ دکھا دیا — {player}۔"],
        "red_card": ["سرخ کارڈ! {player} میدان سے باہر۔"],
        "kickoff": ["کھیل شروع ہو گیا — {team} کی کک آف۔"],
        "substitution": ["{team} کی طرف سے تبدیلی۔"],
        "penalty": ["پنالٹی! {team} کو پنالٹی مل گئی!"],
        "offside": ["آف سائیڈ! {team} کے خلاف جھنڈا بلند۔"],
        "foul": ["فاؤل، ریفری نے سیٹی بجا دی۔"],
        "free_kick": ["{team} کو فری کک۔"],
        "clearance": ["{team} نے گیند کلیئر کر دی۔"],
        "throw_in": ["{team} کو تھرو اِن۔"],
        "ball_out": ["گیند میدان سے باہر۔"],
    },
}

# Team-neutral variants, used when the team is unknown (rather than guessing a side).
NO_TEAM: dict[str, dict[str, list[str]]] = {
    "en": {
        "goal": ["GOAL! {player} finds the net!", "It's in! What a moment!", "GOAL! The net bulges!"],
        "shot": ["{player} has a go!", "A strike from distance!", "He lets fly!"],
        "corner": ["Corner kick.", "It's behind — that's a corner.", "A corner to come."],
        "card": ["The referee reaches for a yellow card.", "Yellow card — {player} goes into the book."],
        "red_card": ["Red card! {player} is sent off!", "Off he goes — a red card!"],
        "kickoff": ["And we're under way.", "Kick-off, and play is under way."],
        "substitution": ["A substitution is being made.", "Change of personnel here."],
        "penalty": ["Penalty! The referee points to the spot!"],
        "offside": ["The flag is up — offside.", "Offside, caught too far forward."],
        "foul": ["Foul given, the referee blows his whistle.", "Free kick awarded after a foul."],
        "free_kick": ["A free kick here.", "A set piece opportunity."],
        "clearance": ["Cleared away.", "Hacked clear by the defence.", "Headed away, danger averted."],
        "throw_in": ["Throw-in, play restarts from the touchline.", "A throw-in down the line.",
                     "Quick throw taken."],
        "ball_out": ["The ball runs out of play.", "That one's drifted out.", "Overhit, and it's out."],
    },
}

# Template words that must never be whitelisted as "common" capitalised words.
NO_TEMPLATE_WORDS = {"player", "team"}

# What we say when a field is unknown — neutral wording rather than a guess.
UNKNOWN = {
    "en": {"player": "a player", "team": "attacking"},
    "ur": {"player": "ایک کھلاڑی", "team": "حملہ آور ٹیم"},
}


def describe_team(ev: Event, match=None) -> str | None:
    if not ev.team:
        return None
    if match is not None:
        if ev.team == "home" and match.home != "home":
            return match.home
        if ev.team == "away" and match.away != "away":
            return match.away
    return ev.team


def render(ev: Event, idx: int = 0, lang: str = "en", seed: int = 0, match=None) -> str:
    lang = lang if lang in TEMPLATES else "en"
    team = describe_team(ev, match)
    if team is None and lang in NO_TEAM:
        variants = NO_TEAM[lang][ev.event]
    else:
        variants = TEMPLATES[lang].get(ev.event) or TEMPLATES["en"][ev.event]
    rng = random.Random(f"{seed}-{idx}-{ev.event}")
    tpl = rng.choice(variants)
    team = team or UNKNOWN[lang]["team"]
    player = ev.player or UNKNOWN[lang]["player"]
    text = tpl.format(player=player, team=team)
    # Tidy the "a player" / "attacking side" phrasings at sentence start.
    return text[0].upper() + text[1:]


# ---- live play-by-play (commentator/live) ---------------------------------------------
# A variant is usable only if every {field} it names is a measured fact for this moment,
# so lines without a known team/direction fall back to the generic variants.
LIVE_TEMPLATES: dict[str, dict[str, list[str]]] = {
    "en": {
        "pass": [
            "{team} knock it about.", "Neat pass from the {team} side.", "{team} keep it moving.",
            "Simple ball, {team} retain possession.", "That's {chain} passes on the bounce for {team}.",
            "{team} stringing them together now, {chain} in a row.", "Patient from {team}.",
            "Played on.", "A tidy little pass.", "Keeping the ball nicely.",
        ],
        "possession": [
            "{team} have it now.", "{team} pick it up.", "The ball's with {team}.",
            "{team} take control.", "Someone gathers it.", "It's picked up.",
        ],
        "turnover": [
            "{team} win it back!", "Turned over, {team} have it now.", "{opponent} give it away, {team} pounce.",
            "Possession changes hands, {team} on the ball.", "Lost it! {team} take over.",
            "Won back by {team}.", "And it's given away.",
        ],
        "carry": [
            "{team} drive forward with it.", "Carried on by {team}, heading {direction}.",
            "Running at them, {team} on the move.", "Space to run into for {team}.",
            "He's away with it.", "Driving on with the ball.",
        ],
        "attack": [
            "{team} pour forward, play heading {direction}!", "{team} on the attack now!",
            "Here come {team}, moving it {direction}.", "{team} building something here.",
            "Momentum with {team}, they're pushing on.", "Play swings {direction}.", "They're pushing forward now.",
        ],
        "roar": [
            "Listen to that crowd!", "The crowd are on their feet!", "Huge noise inside the stadium!",
            "That's got the fans going!", "What a roar from the stands!",
        ],
        "close_up": [
            "A closer look now.", "The camera picks out the moment.", "Let's have another look.",
            "A pause in the action.", "Players catching their breath.", "The camera moves in close.",
            "A moment to take stock.", "Tight on the players now.", "The director goes in close.",
            "Up close with the players.", "A quick breather.", "Taking a moment here.",
        ],
        "stats": [
            "{team} have seen {possession_pct} percent of the ball so far.",
            "{team} dominating possession, {possession_pct} percent of it.",
            "{passes} passes completed so far by {team}.", "{team} are seeing plenty of the ball.",
            "A cagey spell, nobody quite in control.", "Plenty of football still to play.",
        ],
        "play": [
            "{team} keeping hold of it.", "{team} probing, looking for an opening.", "{team} on the ball, moving it {direction}.",
            "Still {team} in possession.", "{team} working it {direction}.", "{team} trying to make something happen.",
            "{opponent} chasing the ball.", "{opponent} pressing.",
            "The ball's being worked around.", "Plenty of bodies around the ball.", "Looking for a way through.",
            "Back and forth it goes.", "The game's opening up now.", "Searching for space.",
            "Both sides fighting for every ball.", "A scrappy spell.",
        ],
        # facts from the broadcaster's commentary (commentator/live/broadcast.py), in our own words
        "intro": ["{home} against {away}, and here we go.", "It's {home} versus {away}.",
                  "{home} take on {away} today. Let's see how this unfolds."],
        "goal": [
            "GOAL! {player} scores for {team}! {scoreline}", "It's in! {player} finds the net! {scoreline}",
            "{player}! That's a goal for {team}! {scoreline}", "GOAL! {team} strike through {player}! {scoreline}",
            "GOAL! {team} have scored! {scoreline}", "It's in for {team}! {scoreline}", "{team} score! {scoreline}",
            "GOAL! {player} with the finish!", "GOAL! It's in!", "It's in! What a moment!",
        ],
        "disallowed": ["Hold on, it's been ruled out! {scoreline}", "No goal! It won't stand after the review. {scoreline}",
                       "Chalked off! The goal doesn't count. {scoreline}", "Ruled out on review. No goal."],
        "save": ["Superb stop from the keeper!", "Saved! Big hands from the goalkeeper.", "{player} keeps it out!",
                 "Brilliant goalkeeping!", "Kept out, and the keeper earns his money.", "The keeper comes to the rescue!"],
        "chance": ["So close!", "Inches away!", "{player} nearly had it!", "That was a real chance!",
                   "Just off target!", "{team} so close there!", "Oh, that was nearly it!", "Agonisingly close!"],
        "card": ["Yellow card shown.", "{player} goes into the book.", "The referee reaches for a yellow.",
                 "A booking there."],
        "red_card": ["Red card! {player} is off!", "Sent off! Down to ten.", "Red card, and he has to go!"],
        "penalty": ["Penalty! The referee points to the spot!", "It's a penalty!"],
        "corner": ["{team} win a corner.", "It's behind for a corner.", "A corner to come here.", "Corner kick."],
        "free_kick": ["Set piece opportunity here.", "{team} with a free kick.", "Free kick, and a chance to load the box."],
        "injury": ["A player's down and needs treatment.", "{player} looks hurt.", "Treatment needed on the pitch here.",
                   "Concern here, someone's down."],
        "substitution": ["A change is on the way.", "Substitution for {team}.", "Fresh legs coming on."],
        "player": ["{player} on the ball.", "Here's {surname}.", "{surname} again.", "{surname} gets involved.",
                   "Now {surname}.", "{surname} with it.", "{surname} looking for an opening.",
                   "{surname} picks it up.", "Over to {surname}.", "{surname} in the thick of it.",
                   "{surname} for {team}.", "{team} work it to {surname}."],
        "full_time": ["That's full time! {home} {home_goals}, {away} {away_goals}.",
                      "The final whistle goes. {scoreline}", "It's all over. {home} {home_goals}, {away} {away_goals}."],
        "half_time": ["Half time. {scoreline}", "That's the break. {home} {home_goals}, {away} {away_goals}."],
        "celebration": ["{surname} wheels away to celebrate.", "Here's another look at the {surname} goal.",
                        "{team} players mob {surname}.", "The {team} fans are loving this.",
                        "Celebrations for {team}.", "Let's see that again.", "A goal worth watching twice."],
        "score": ["{scoreline}", "{home} {home_goals}, {away} {away_goals} as it stands.",
                  "As it stands, {scoreline_lc}", "Still {lead_score} to {leader}.", "{leader} in control at {lead_score}."],
    },
    "ur": {
        "pass": ["{team} گیند گھما رہے ہیں۔", "خوبصورت پاس، {team}۔", "{team} کے مسلسل {chain} پاس۔", "گیند آگے بڑھائی گئی۔"],
        "possession": ["اب گیند {team} کے پاس ہے۔", "گیند سنبھال لی گئی۔"],
        "turnover": ["{team} نے گیند چھین لی!", "گیند ہاتھ سے نکل گئی!"],
        "carry": ["{team} گیند لے کر آگے بڑھ رہے ہیں۔", "گیند کے ساتھ دوڑ!"],
        "attack": ["{team} حملہ آور ہیں!", "کھیل {direction} کی طرف جا رہا ہے۔", "حملہ جاری ہے!"],
        "roar": ["تماشائیوں کا شور سنیے!", "اسٹیڈیم گونج اٹھا!"],
        "close_up": ["ایک قریبی منظر۔", "کھیل میں ایک وقفہ۔"],
        "stats": ["{team} کے پاس {possession_pct} فیصد گیند رہی ہے۔", "ابھی بہت کھیل باقی ہے۔"],
        "play": ["{team} گیند اپنے پاس رکھے ہوئے ہیں۔", "کھیل جاری ہے۔", "جگہ کی تلاش جاری ہے۔", "دونوں ٹیمیں ہر گیند کے لیے لڑ رہی ہیں۔"],
        "intro": ["{home} بمقابلہ {away}، کھیل شروع۔"],
        "goal": ["گول! {player} نے {team} کے لیے گول کر دیا! {score}", "گول! {team} نے گول کر دیا! {score}", "گول!"],
        "disallowed": ["گول مسترد کر دیا گیا!"],
        "save": ["زبردست بچاؤ!", "گول کیپر نے گیند روک لی!"],
        "chance": ["بہت قریب!", "یہ تو گول ہوتے ہوتے رہ گیا!"],
        "player": ["گیند {player} کے پاس۔", "اب {player}۔"],
        "full_time": ["کھیل ختم! {home} {home_goals}، {away} {away_goals}۔"],
        "score": ["{home} {home_goals}، {away} {away_goals}۔"],
    },
}
UR_DIRECTION = {"left": "بائیں", "right": "دائیں"}

_FIELD = __import__("re").compile(r"{(\w+)}")


def _broadcast_fields(ev: Event, lang: str) -> dict:
    """Score / name fields for moments taken from the broadcaster's commentary."""
    m = ev.meta
    out = {"player": ev.player, "surname": ev.player.split()[-1] if ev.player else None,
           "home": m.get("home"), "away": m.get("away"), "home_goals": m.get("home_goals"),
           "away_goals": m.get("away_goals"), "score": m.get("score"), "leader": m.get("leader")}
    sc = m.get("score")
    if sc and "-" in str(sc):
        a, b = (int(x) for x in str(sc).split("-"))
        out["lead_score"] = f"{max(a, b)}-{min(a, b)}"
        if lang == "en":
            if out["leader"]:
                out["scoreline"] = f"{out['leader']} lead {out['lead_score']}."
            elif a == b:
                out["scoreline"] = f"All square at {sc}."
            if out.get("scoreline"):  # "As it stands, Portugal lead 2-0." / "..., all square at 1-1."
                sl = out["scoreline"]
                out["scoreline_lc"] = sl[0].lower() + sl[1:] if sl.startswith("All ") else sl
    if out["leader"] is None:
        out["lead_score"] = None
    return out


def render_live(ev: Event, idx: int = 0, lang: str = "en", seed: int = 0, avoid: set[str] | None = None) -> str:
    lang = lang if lang in LIVE_TEMPLATES else "en"
    m = ev.meta
    kit = lambda k: k.title() if isinstance(k, str) and lang == "en" else k  # noqa: E731  "red" -> "Red"
    facts = {"team": kit(ev.team), "opponent": kit(m.get("opponent")), "chain": m.get("pass_chain"),
             "direction": m.get("direction"), "possession_pct": m.get("possession_pct"), "passes": m.get("passes")}
    if lang == "ur" and facts["direction"]:
        facts["direction"] = UR_DIRECTION.get(facts["direction"], facts["direction"])
    if facts["chain"] is not None and facts["chain"] < 3:
        facts["chain"] = None  # "2 passes in a row" isn't worth saying
    facts.update(_broadcast_fields(ev, lang))
    have = {k for k, v in facts.items() if v is not None}
    variants = LIVE_TEMPLATES[lang].get(ev.event) or LIVE_TEMPLATES["en"][ev.event]
    vals = {k: v for k, v in facts.items() if v is not None}
    ok = [v for v in variants if set(_FIELD.findall(v)) <= have]
    # prefer the most specific variants (most measured facts), then ones not said recently
    best = max((len(set(_FIELD.findall(v))) for v in ok), default=0)
    if ev.event in ("goal", "disallowed", "full_time", "half_time"):
        ok = [v for v in ok if len(set(_FIELD.findall(v))) == best] or ok  # say the scorer when we know him
    cap = lambda x: x[0].upper() + x[1:]  # noqa: E731
    lines = [cap(v.format(**vals)) for v in ok]
    fresh = [ln for ln in lines if ln not in (avoid or set())] or lines
    rng = random.Random(f"{seed}-{idx}-{ev.event}-{ev.t}")
    return rng.choice(fresh)
