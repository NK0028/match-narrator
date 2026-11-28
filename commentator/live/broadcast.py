"""Facts from the broadcaster's own commentary, for videos that already have it.

The tracker can see players and a ball but not who anyone is, or that a goal went in.
A broadcast's commentary track says exactly that. We transcribe it locally (Whisper on
the Mac's GPU, ~17x real time) and pull out, with plain rules:

  teams (country / club names), player names (grouping Whisper's spellings),
  goals with scorer, team and running score, disallowed goals, saves, chances,
  cards, corners, injuries, substitutions, half / full time, and "player on the ball".

Our commentator says these facts in its own words: every line is checked so it never
repeats four words in a row from what the broadcaster said nearby. The transcript stays
on this machine (outputs/, git-ignored).
"""
from __future__ import annotations

import difflib
import hashlib
import json
import logging
import os
import re
import threading
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from ..schema import Event

log = logging.getLogger(__name__)
SR = 16000
WHISPER_REPO = os.environ.get("WHISPER_MODEL", "mlx-community/whisper-small-mlx")


@dataclass
class Segment:
    t0: float
    t1: float
    text: str


# ---- transcription ----------------------------------------------------------------
def whisper_available() -> bool:
    if os.environ.get("LIVE_TRANSCRIBE", "1") == "0":
        return False
    try:
        import mlx_whisper  # noqa: F401

        return True
    except Exception:
        return False


def _cache_path(video: str, cache_dir: str) -> str:
    h = hashlib.sha1()
    with open(video, "rb") as f:
        h.update(f.read(4 << 20))
    h.update(str(os.path.getsize(video)).encode())
    h.update(WHISPER_REPO.encode())
    return os.path.join(cache_dir, h.hexdigest()[:16] + ".json")


class Transcriber:
    """Transcribes a video's audio in chunks on a background thread.

    `segments` grows as chunks finish; `done_t` is the media time transcribed so far.
    A finished transcript is cached by file hash, so re-uploading the same match is instant.
    """

    FIRST_CHUNK_S = 60.0
    CHUNK_S = 120.0

    def __init__(self, video: str, samples: np.ndarray | None, cache_dir: str | None = None, language: str = "en"):
        self.video, self.samples, self.language = video, samples, language
        self.cache_dir = cache_dir
        self.segments: list[Segment] = []
        self.done_t = 0.0
        self.finished = False
        self.error: str | None = None
        self.cond = threading.Condition()
        self.thread: threading.Thread | None = None

    @property
    def duration(self) -> float:
        return len(self.samples) / SR if self.samples is not None else 0.0

    def start(self) -> "Transcriber":
        self.thread = threading.Thread(target=self._run, name="transcribe", daemon=True)
        self.thread.start()
        return self

    def wait_until(self, t: float, timeout: float = 30.0) -> None:
        """Block until media time `t` is transcribed (or the transcript is finished)."""
        with self.cond:
            self.cond.wait_for(lambda: self.finished or self.done_t >= t, timeout=timeout)

    def _run(self) -> None:
        try:
            cache = _cache_path(self.video, self.cache_dir) if self.cache_dir else None
            if cache and os.path.exists(cache):
                with open(cache) as f:
                    segs = [Segment(**s) for s in json.load(f)]
                with self.cond:
                    self.segments, self.done_t = segs, self.duration
                return
            import mlx_whisper

            t0 = 0.0
            while self.samples is not None and t0 < self.duration:
                t1 = min(self.duration, t0 + (self.FIRST_CHUNK_S if t0 == 0 else self.CHUNK_S))
                chunk = self.samples[int(t0 * SR): int(t1 * SR)].astype(np.float32)
                r = mlx_whisper.transcribe(chunk, path_or_hf_repo=WHISPER_REPO, language=self.language,
                                           condition_on_previous_text=False, verbose=None)
                new = [Segment(round(t0 + s["start"], 2), round(t0 + s["end"], 2), s["text"].strip())
                       for s in r.get("segments", []) if s.get("text", "").strip()]
                with self.cond:
                    self.segments.extend(new)
                    self.done_t = t1
                    self.cond.notify_all()
                t0 = t1
            if cache:
                os.makedirs(self.cache_dir, exist_ok=True)
                with open(cache, "w") as f:
                    json.dump([s.__dict__ for s in self.segments], f)
        except Exception as e:  # transcription is a bonus: never fail the session over it
            log.warning("broadcast transcription failed: %s", e)
            self.error = str(e)
        finally:
            with self.cond:
                self.finished = True
                self.cond.notify_all()


# ---- vocabulary ---------------------------------------------------------------------
# Home-kit colour (as named by teams.colour_name) for teams we can map onto tracked kits.
TEAM_KITS: dict[str, str] = {
    "Argentina": "sky blue", "Australia": "yellow", "Austria": "red", "Belgium": "red", "Brazil": "yellow",
    "Cameroon": "green", "Canada": "red", "Chile": "red", "Colombia": "yellow", "Costa Rica": "red",
    "Croatia": "red", "Denmark": "red", "Ecuador": "yellow", "Egypt": "red", "England": "white",
    "France": "blue", "Germany": "white", "Ghana": "white", "Iran": "white", "Italy": "blue",
    "Japan": "blue", "Mexico": "green", "Morocco": "red", "Netherlands": "orange", "Nigeria": "green",
    "Norway": "red", "Pakistan": "green", "Paraguay": "red", "Peru": "white", "Poland": "white",
    "Portugal": "red", "Qatar": "claret", "Saudi Arabia": "green", "Scotland": "navy", "Senegal": "white",
    "Serbia": "red", "South Africa": "yellow", "South Korea": "red", "Spain": "red", "Sweden": "yellow",
    "Switzerland": "red", "Tunisia": "red", "Turkey": "red", "Ukraine": "yellow", "Uruguay": "sky blue",
    "USA": "white", "United States": "white", "Uzbekistan": "white", "Wales": "red", "Algeria": "white",
    "Ivory Coast": "orange", "Jordan": "white", "New Zealand": "white", "Panama": "red", "Haiti": "blue",
    "Curacao": "blue", "Cape Verde": "blue", "Iraq": "green", "Czechia": "red", "Hungary": "red",
    "Greece": "white", "Ireland": "green", "Iceland": "blue", "Romania": "yellow", "Slovakia": "white",
    "Slovenia": "white", "Albania": "red", "Georgia": "white", "Venezuela": "claret", "Bolivia": "green",
    "India": "blue", "China": "red", "Indonesia": "red",
    # clubs
    "Arsenal": "red", "Chelsea": "blue", "Liverpool": "red", "Manchester United": "red",
    "Manchester City": "sky blue", "Tottenham": "white", "Everton": "blue", "Newcastle": "black",
    "Aston Villa": "claret", "West Ham": "claret", "Leicester": "blue", "Southampton": "red",
    "West Brom": "navy", "Real Madrid": "white", "Barcelona": "claret", "Atletico Madrid": "red",
    "Bayern": "red", "Dortmund": "yellow", "Juventus": "white", "Inter": "blue", "Milan": "red",
    "Napoli": "sky blue", "Roma": "claret", "PSG": "navy", "Ajax": "white", "Benfica": "red",
    "Porto": "blue", "Sporting": "green", "Celtic": "green", "Rangers": "blue",
}
_TEAM_ALIASES = {"united states": "USA", "the us": "USA", "korea republic": "South Korea", "holland": "Netherlands",
                 "man united": "Manchester United", "man city": "Manchester City", "spurs": "Tottenham",
                 "paris saint-germain": "PSG", "bayern munich": "Bayern", "inter milan": "Inter", "ac milan": "Milan"}
_TEAM_RE = re.compile(r"\b(" + "|".join(sorted((re.escape(k) for k in list(TEAM_KITS) + list(_TEAM_ALIASES)),
                                              key=len, reverse=True)) + r")\b", re.I)

NUM = {"nil": 0, "zero": 0, "none": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
       "seven": 7, "eight": 8, "nine": 9, "ten": 10, **{str(i): i for i in range(11)}}
_N = r"(nil|zero|one|two|three|four|five|six|seven|eight|nine|ten|\d{1,2})"

# A goal, said in a way a recap or a near miss would not be
GOAL_STRONG = re.compile(
    r"\bscores? again\b|\bscores\b(?! ?sheet)|\bhe'?s done it\b|\bshe'?s done it\b|\bback of the net\b"
    r"|\bit'?s in\b|\bin the net\b|\braised? the score\b|\bmakes? it " + _N + r"\b"
    r"|\b(smash|drill|fire|slot|tuck|curl|bundle|poke|blast|stab|roll|head|sweep|rifle|lash|steer)(s|es|ed)? "
    r"(it |the ball |one )?(in|home|into)\b|\bnumber (two|three|four|five|six|seven|eight)\b", re.I)
GOAL_STRONG = re.compile(GOAL_STRONG.pattern + r"|\bscores?\s*!|" + _TEAM_RE.pattern + r"\s+(have )?scored?\b", re.I)
GOAL_WEAK = re.compile(r"\bgoals?\b(?!keep|kick|line|post|mouth|side)", re.I)
DISALLOW = re.compile(r"\bafter (a |the )?review\b|\btaken away\b|\bruled out\b|\bdisallow|\bno goal\b"
                      r"|\bchalked off\b|\bvar\b|\bnot given\b|\bcancelled out\b", re.I)
SAVE = re.compile(r"\bwhat a save\b|\b(great|good|fine|brilliant|superb|big) save\b|\bsaved\b|\bbeaten away\b"
                  r"|\btipped (it )?(over|round|away)\b|\bkeeps? it out\b|\bdeny\b|\bdenied\b|\bparr(y|ied)\b", re.I)
CHANCE = re.compile(r"\b(goes|went|just|flashes|drifts|fires|curls) (wide|over)\b|\bover the bar\b|\boff the line\b"
                    r"|\bhits? the (post|bar|woodwork|crossbar)\b|\bso close\b|\bdoesn'?t miss by much\b|\bnot far off\b"
                    r"|\bcan'?t quite\b|\bwasn'?t far off\b|\bnarrowly\b|\bshould have scored\b|\bjust wide\b", re.I)
YELLOW = re.compile(r"\byellow card\b|\bbooked\b|\bbooking\b|\bcaution(ed)?\b", re.I)
RED = re.compile(r"\bred card\b|\bsent off\b|\bmarching orders\b", re.I)
CORNER = re.compile(r"\bcorner\b(?! of)", re.I)
FREE_KICK = re.compile(r"\bfree[- ]kick\b|\bset piece\b", re.I)
PENALTY = re.compile(r"\bpenalty\b(?! (spot|area|box))|\bpoints to the spot\b", re.I)
INJURY = re.compile(r"\binjur(y|ed)\b|\bpicked up a knock\b|\bstretcher\b|\bcarr(y|ied) him off\b|\bgoes down\b", re.I)
SUB = re.compile(r"\bcomes? on\b|\bcoming on\b|\bsubstitut|\breplaced by\b|\bmakes? way\b|\bcoming off\b", re.I)
FULL_TIME = re.compile(r"\bfull[- ]time\b|\bfinal whistle\b", re.I)
HALF_TIME = re.compile(r"\bhalf[- ]time\b", re.I)

# Capitalised words that are not player names
NOT_NAMES = {
    "i", "i'm", "i've", "i'll", "i'd", "fifa", "uefa", "world", "cup", "league", "premier", "champions", "euro",
    "var", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "january", "february",
    "march", "april", "may", "june", "july", "august", "september", "october", "november", "december",
    "god", "goodness", "oh", "ooh", "wow", "yes", "no", "well", "and", "but", "so", "now", "what", "the", "a",
    "cheering", "applause", "music", "laughter", "european", "asian", "african", "american", "south", "central",
    "north", "stadium", "ref", "referee", "keeper", "mr", "sir", "okay", "ok", "hey", "look", "final", "five",
    "four", "three", "two", "one", "six", "seven", "eight", "nine", "ten",
    "red", "white", "blue", "black", "yellow", "green", "orange", "sky", "navy", "claret", "purple", "pink",
}
# a summary of goals already scored ("X on the score sheet, Y and an own goal from Z")
RECAP = re.compile(r"\bscore ?sheet\b|\bscorers?\b|\ball-time\b|\bgot (two|three|his|her|their)\b"
                   r"|\bbrace\b|\bsurpass", re.I)
# "maybe still time for one last goal" is a hope, not a goal
HYPOTHETICAL = re.compile(r"\b(still time|looking for|wants?|would|could|might|maybe|one last|another|"
                          r"hat[- ]?trick|almost|nearly|if)\b", re.I)


def _common_words() -> set[str]:
    words = set()
    try:
        with open("/usr/share/dict/words") as f:  # lowercase entries = ordinary English words
            words = {w.strip() for w in f if w[:1].islower()}
    except OSError:
        pass
    from ..generation.guard import COMMON_CAPS

    return words | COMMON_CAPS | NOT_NAMES


_COMMON: set[str] | None = None


def _canon_team(s: str) -> str:
    k = s.lower()
    if k in _TEAM_ALIASES:
        return _TEAM_ALIASES[k]
    return next(t for t in TEAM_KITS if t.lower() == k)


def teams_in(text: str) -> list[str]:
    return [_canon_team(m.group(1)) for m in _TEAM_RE.finditer(text)]


def _like_team(w: str) -> bool:  # Whisper's "Bekistan" for Uzbekistan
    return any(difflib.SequenceMatcher(None, w.lower(), t.lower()).ratio() >= 0.75 for t in TEAM_KITS)


def _name_runs(text: str) -> list[tuple[str, bool]]:
    """Runs of capitalised words -> (run, starts the sentence)."""
    global _COMMON
    if _COMMON is None:
        _COMMON = _common_words()
    out = []
    for m in re.finditer(r"[A-Z][a-zA-Z'\u00C0-\u017F]+(?:\s+[A-Z][a-zA-Z'\u00C0-\u017F]+)*", text):
        words = [w.rstrip("'s").rstrip("'") if w.endswith("'s") else w for w in m.group(0).split()]
        start = m.start() == 0 or text[:m.start()].rstrip()[-1:] in ".!?,"
        if _TEAM_RE.fullmatch(" ".join(words)) or re.search(r"\b(in|at|from)\s*$", text[:m.start()]):
            continue  # a team, or a place ("in Houston")
        words = [w for w in words if not re.search(r"'(ve|re|ll|d|m|t)$", w.lower()) and not _like_team(w)
                 and not w.isupper()]  # Whisper's [BEEP] / CHEERING markers
        keep = [w for w in words if w.lower() not in NOT_NAMES and not _TEAM_RE.fullmatch(w)]
        # an ordinary English word at the start of a sentence is just capitalised, not a name
        if start and keep and keep[0] == words[0] and keep[0].lower() in _COMMON:
            keep = keep[1:]
        keep = [w for w in keep if len(w) >= 3 and (w.lower() not in _COMMON or len(keep) > 1)]
        if keep:
            out.append((" ".join(keep[-2:]), start))
    return out


# ---- extraction ---------------------------------------------------------------------
@dataclass
class Goal:
    t: float
    cue_t: float
    player: str | None
    team: str | None
    disallowed_t: float | None = None
    score: dict[str, int] = field(default_factory=dict)


@dataclass
class BroadcastFacts:
    teams: list[str]
    names: dict[str, str]  # alias (any spelling / surname) -> canonical display name
    player_team: dict[str, str]
    goals: list[Goal]
    events: list[Event]

    def score_at(self, t: float) -> dict[str, int]:
        s = {k: 0 for k in self.teams}
        for g in self.goals:
            if g.t <= t and g.team and not (g.disallowed_t is not None and g.disallowed_t <= t):
                s[g.team] = s.get(g.team, 0) + 1
        return s


class NameBook:
    """Groups Whisper's spellings of a name (Mendes / Mendez, Christiana / Cristiano Ronaldo)."""

    @staticmethod
    def _similar(a: str, b: str) -> bool:
        return difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio() >= 0.8

    def __init__(self, runs: list[str]):
        pairs = [r.split() for r in runs if len(r.split()) == 2]
        firsts = Counter(w[0] for w in pairs)
        singles = [r for r in runs if len(r.split()) == 1]
        # surnames: the last word of full names, plus lone words that aren't someone's first name
        sur_words = Counter([w[1] for w in pairs] + [r for r in singles
                                                     if not any(self._similar(r, f) for f in firsts)])
        self.cluster: dict[str, str] = {}  # spelling -> canonical surname
        for w, _ in sur_words.most_common():
            hit = next((c for c in dict.fromkeys(self.cluster.values()) if self._similar(w, c)), None)
            self.cluster[w] = hit or w
        full = Counter((w[0], self.cluster[w[1]]) for w in pairs)
        self.full: dict[str, str] = {}  # canonical surname -> "First Last" (most common spelling)
        self.first: dict[str, str] = {}  # first name spelling -> canonical surname
        for (first, sur), _ in full.most_common():
            self.full.setdefault(sur, f"{first} {sur}")
            self.first.setdefault(first, sur)
        for r in singles:  # "Christiana" alone -> the Ronaldo who is sometimes "Christiana Ronaldo"
            if r not in self.cluster and r not in self.first:
                f = next((f for f in self.first if self._similar(r, f)), None)
                if f:
                    self.first[r] = self.first[f]
        self.count = Counter(self.canon(r) for r in runs)

    def canon(self, run: str) -> str | None:
        w = run.split()
        if len(w) == 1 and w[0] in self.first:
            return self.first[w[0]]
        return self.cluster.get(w[-1])

    def display(self, sur: str) -> str:
        return self.full.get(sur, sur)


def _excl(s: Segment) -> bool:
    return "!" in s.text


def extract(segments: list[Segment], until: float | None = None, home: str | None = None,
            away: str | None = None) -> BroadcastFacts:
    """Rule-based facts from timestamped commentary (deterministic; cheap to re-run as it grows)."""
    segs = [s for s in segments if until is None or s.t0 <= until]
    # teams: the two most-mentioned, unless the uploader named them
    tc = Counter(t for s in segs for t in teams_in(s.text))
    teams = [t for t in (home, away) if t and t not in ("home", "away")]
    teams += [t for t, _ in tc.most_common() if t not in teams][: 2 - len(teams)]

    # places: anything said as "in X" / "at X" (the venue), wherever else it turns up ("Houston!")
    places = {m.group(1) for s in segs for m in re.finditer(r"\b(?:in|at)\s+([A-Z][a-z]+)", s.text)}
    runs_by_seg = [[" ".join(w for w in r.split() if w not in places) for r, _ in _name_runs(s.text)] for s in segs]
    runs_by_seg = [[r for r in rs if r] for rs in runs_by_seg]
    book = NameBook([r for rs in runs_by_seg for r in rs])
    seg_names = [[n for n in (book.canon(r) for r in rs) if n] for rs in runs_by_seg]
    # a name must turn up twice, or be shouted, before we'll say it
    known = {n for n, c in book.count.items() if n and (c >= 2 or any(
        n in seg_names[i] and _excl(segs[i]) and len(segs[i].text.split()) <= 5 for i in range(len(segs))))}
    seg_names = [[n for n in ns if n in known] for ns in seg_names]

    # player -> team by co-occurrence (same or neighbouring line)
    co: dict[str, Counter] = {}
    for i in range(len(segs)):
        near = [t for j in range(max(0, i - 2), min(len(segs), i + 3)) if abs(segs[j].t0 - segs[i].t0) <= 4
                for t in teams_in(segs[j].text) if t in teams]
        for n in seg_names[i]:
            co.setdefault(n, Counter()).update(near)
    player_team = {}
    for n, c in co.items():
        (best, k), *rest = c.most_common() or [(None, 0)]
        if best and k >= 1 and (not rest or k >= 2 * rest[0][1]):
            player_team[n] = best

    goals = _goals(segs, seg_names, teams, player_team, book)
    events = _events(segs, seg_names, goals, teams, player_team, book)
    names = {**{s: book.display(c) for s, c in book.cluster.items() if c in known},
             **{f: book.display(c) for f, c in book.first.items() if c in known}}
    return BroadcastFacts(teams, names, player_team, goals, events)


def _goals(segs, seg_names, teams, player_team, book) -> list[Goal]:
    cues = []
    for i, s in enumerate(segs):
        if GOAL_STRONG.search(s.text):
            cues.append(i)
        elif (GOAL_WEAK.search(s.text) and not HYPOTHETICAL.search(s.text) and not RECAP.search(s.text)
              and len(set(seg_names[i])) < 2
              and any(_excl(p) and s.t0 - 35 <= p.t0 <= s.t0 + 3 for p in segs)):
            cues.append(i)
    # one goal per cluster of cues (commentators say "goal" several times, then show replays)
    clusters: list[list[int]] = []
    for i in cues:
        gap = segs[i].t0 - segs[clusters[-1][-1]].t0 if clusters else 1e9
        if gap <= 45 and not (_excl(segs[i]) and gap >= 15):  # a fresh shout after a lull is a new goal
            clusters[-1].append(i)
        else:
            clusters.append([i])
    goals: list[Goal] = []
    prev_end = -1e9
    for cl in clusters:
        c0, c1 = segs[cl[0]], segs[cl[-1]]
        # the goal itself is the first shout shortly before the first cue (after the last goal)
        # ... but not a shout that belongs to a save or near miss in between
        after = max([prev_end, c0.t0 - 35] + [segs[j].t0 for j in range(len(segs))
                                               if c0.t0 - 35 < segs[j].t0 < c0.t0 and not GOAL_STRONG.search(segs[j].text)
                                               and (SAVE.search(segs[j].text) or CHANCE.search(segs[j].text))])
        shouts = [j for j in range(len(segs)) if _excl(segs[j]) and after < segs[j].t0 < c0.t0]
        if not shouts and _excl(c0):
            shouts = [cl[0]]
        # the burst of shouting that ends at the cue (an earlier, separate shout is another incident)
        k = len(shouts) - 1
        while k > 0 and segs[shouts[k]].t0 - segs[shouts[k - 1]].t0 <= 6:
            k -= 1
        j0 = shouts[k] if shouts else None
        t = segs[j0].t0 if j0 is not None else max(prev_end, c0.t0 - 4.0)
        # scorer: a name in the shout or the cue; else no name rather than a guess
        cand = (seg_names[j0] if j0 is not None else []) + [n for i in cl for n in seg_names[i]]
        if not cand and j0 is not None:  # "Rafael!" ... "who smashes in" -> the shout just before
            cand = [n for j in range(j0, cl[0] + 1) if _excl(segs[j]) for n in seg_names[j]]
        if not cand and re.match(r"\s*(and )?(who|he|she)\b", c0.text, re.I):  # "... Leao. Who smashes it in"
            cand = [n for j in range(len(segs)) if c0.t0 - 35 <= segs[j].t0 < c0.t0 for n in seg_names[j]][-1:]
        player = cand[0] if cand else None
        window = [tm for j in range(len(segs)) if t - 5 <= segs[j].t0 <= c1.t0 + 20
                  for tm in teams_in(segs[j].text) if tm in teams]
        team = Counter(window).most_common(1)[0][0] if window else player_team.get(player)
        if team is None and player in player_team:
            team = player_team[player]
        goals.append(Goal(t=round(t, 2), cue_t=c0.t0, player=book.display(player) if player else None, team=team))
        prev_end = c1.t0
    for s in segs:  # overturned on review: the latest goal in the previous ~90 s
        if DISALLOW.search(s.text):
            g = next((g for g in reversed(goals) if g.t <= s.t0 <= g.t + 90), None)
            if g and g.disallowed_t is None:
                g.disallowed_t = s.t0
    score = {k: 0 for k in teams}
    for g in goals:
        if g.team and g.disallowed_t is None:
            score[g.team] = score.get(g.team, 0) + 1
        g.score = dict(score)
    return goals


def _fmt_score(score: dict[str, int], teams: list[str]) -> str | None:
    if len(teams) < 2:
        return None
    return f"{score.get(teams[0], 0)}-{score.get(teams[1], 0)}"


def _events(segs, seg_names, goals, teams, player_team, book) -> list[Event]:
    evs: list[Event] = []

    def add(kind, t, player=None, team=None, **meta):
        meta = {k: v for k, v in meta.items() if v is not None}
        evs.append(Event(event=kind, t=max(0.0, round(t, 2)), team=team,
                         player=book.display(player) if player else None,
                         confidence=0.8, meta={"src": "broadcast", **meta}))

    if len(teams) == 2:
        add("intro", 0.5, home=teams[0], away=teams[1])
    busy = []  # (t0, t1) windows already covered by a goal / big moment
    for g in goals:
        opp = next((t for t in teams if t != g.team), None) if g.team else None
        score = _fmt_score(g.score if g.disallowed_t is None else _before(goals, g, teams), teams)
        add("goal", g.t, team=g.team, opponent=opp, score=score if g.team else None, scorer=g.player,
            leader=_leader(g.score, teams) if g.team and g.disallowed_t is None else None)
        evs[-1].player = g.player
        if g.disallowed_t is not None:
            add("disallowed", g.disallowed_t, score=_fmt_score(_before(goals, g, teams), teams))
        busy.append((g.t - 3, max(g.cue_t, g.disallowed_t or 0) + 25))

    def free(t):
        return not any(a <= t <= b for a, b in busy)

    last = {}
    for i, s in enumerate(segs):
        x = s.text
        names = seg_names[i]
        p = names[0] if names else None
        if not free(s.t0):
            continue
        kind = None
        if RED.search(x):
            kind = "red_card"
        elif YELLOW.search(x):
            kind = "card"
        elif PENALTY.search(x):
            kind = "penalty"
        elif SAVE.search(x):
            kind = "save"
        elif CHANCE.search(x):
            kind = "chance"
        elif INJURY.search(x):
            kind = "injury"
        elif SUB.search(x):
            kind = "substitution"
        elif CORNER.search(x):
            kind = "corner"
        elif FREE_KICK.search(x):
            kind = "free_kick"
        elif FULL_TIME.search(x):
            kind = "full_time"
        elif HALF_TIME.search(x):
            kind = "half_time"
        if kind:
            if kind in last and s.t0 - last[kind] < 20:
                continue  # the same incident described twice
            last[kind] = s.t0
            meta = {}
            if kind in ("full_time", "half_time") and len(teams) == 2:
                sc = _score_at(goals, s.t0, teams)
                meta = {"home": teams[0], "away": teams[1], "home_goals": sc.get(teams[0], 0),
                        "away_goals": sc.get(teams[1], 0), "score": _fmt_score(sc, teams)}
            # who saved / was booked is often unclear in a highlight; only name them when said in that line
            who = p if kind in ("save", "chance", "card", "red_card", "injury") else None
            add(kind, s.t0, player=who, team=player_team.get(who) if who else None, **meta)
            continue
        # a name called out during play: that player is on the ball now
        if p and (len(x.split()) <= 7 or _excl(s)):
            add("player", s.t0, player=p, team=player_team.get(p), shout=_excl(s) or None)
    evs.sort(key=lambda e: e.t)
    return evs


def _before(goals, g, teams):
    i = goals.index(g)
    return dict(goals[i - 1].score) if i else {k: 0 for k in teams}


def _leader(score, teams):
    if len(teams) < 2 or score.get(teams[0], 0) == score.get(teams[1], 0):
        return None
    return max(teams, key=lambda k: score.get(k, 0))


def _score_at(goals, t, teams):
    s = {k: 0 for k in teams}
    for g in goals:
        if g.t <= t:
            s = dict(g.score)
    return s


# ---- kits -> teams ------------------------------------------------------------------
def map_kits(kits: list[str] | set[str], teams: list[str]) -> dict[str, str]:
    """Tracked kit colour -> team name, when the teams' home colours tell them apart."""
    kits = [k for k in kits if k]
    if len(kits) != 2 or len(teams) != 2:
        return {}
    base = lambda k: re.sub(r" \([AB]\)$", "", k)  # noqa: E731
    col = [TEAM_KITS.get(t) for t in teams]
    for a, b in ((0, 1), (1, 0)):
        if col[a] and base(kits[a]) == col[a] and base(kits[b]) != col[a]:
            return {kits[a]: teams[0], kits[b]: teams[1]} if a == 0 else {kits[a]: teams[1], kits[b]: teams[0]}
    for i, k in enumerate(kits):  # one team's colour matches one kit
        for ti, c in enumerate(col):
            if c and base(k) == c and all(base(o) != c for o in kits if o != k):
                other = next(o for o in kits if o != k)
                return {k: teams[ti], other: teams[1 - ti]}
    return {}


# ---- "in our own words" -------------------------------------------------------------
def _grams(text: str, n: int = 4) -> set[tuple[str, ...]]:
    w = re.findall(r"[a-z0-9']+", text.lower())
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def copies(line: str, segments: list[Segment], t: float, window_s: float = 30.0, n: int = 4) -> bool:
    """True if `line` repeats n words in a row from the broadcaster within ±window_s."""
    g = _grams(line, n)
    if not g:
        return False
    return any(g & _grams(s.text, n) for s in segments if abs(s.t0 - t) <= window_s)
