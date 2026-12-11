"""Deterministic extraction of zones (rooms) and volume from a French utterance.

Why this exists: in the v1 protocol the 8B model lost the zone as soon as the
action was not `play` ("monte le son dans le salon" -> whole house), invented
zones ("partout" -> every value of the enum) or confused two zones with a
"move". Recognising "dans la chambre" does not need a language model: a
CLOSED vocabulary anchored by a preposition does better, and always the same
way. In the production pipeline (schema v4) these fields are therefore removed
from the tool schema and extracted *before* the model; the evaluation imports
the very same module so that evaluation and production agree.

The module is pure (no I/O, no network). The vocabulary is data
(config/zones.json), not code.

Traps covered by the tests (case ids from data/cases.jsonl):
  * negation: "pas dans la chambre, dans le bureau" -> [bureau]          (Z06)
  * "partout", "toute la maison" -> the root, whatever else is named     (A03, Z04)
  * two zones: "dans le salon et dans la cuisine" -> [salon, cuisine]    (Z03)
  * a zone on a non-play action: "monte le son dans le salon"            (V02, V04, X02)
  * a room word inside a title ("Chambre avec vue") is NOT a zone: only an
    anchored form ("dans la chambre", "au salon") counts.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_VOCAB_PATH = Path(__file__).resolve().parent.parent / "config" / "zones.json"

# Built-in fallback, identical to config/zones.json. The root zone stands for
# "the whole home"; naming it means "everywhere".
FALLBACK_ROOT = "home"
FALLBACK_ALIASES: dict[str, list[str]] = {
    "home": ["l'appart", "l'appartement", "la maison", "partout", "toute la maison",
             "tout l'appart", "tout l'appartement", "toutes les pièces", "chaque pièce"],
    "salon": ["salon", "séjour", "living", "pièce à vivre", "living room"],
    "chambre": ["chambre", "chambre à coucher", "bedroom"],
    "cuisine": ["cuisine", "kitchen"],
    "bureau": ["bureau", "office"],
    "entree": ["entrée", "couloir"],
}

# Prepositions that ANCHOR a zone: "dans le salon", "au salon", "en cuisine",
# "vers la chambre", "sur la terrasse". A room word without an anchor is ignored.
_PREP = r"(?:dans|au|à|a|en|vers|sur|pour|in)"
_ART = r"(?:toute? +l[ae'] ?|tous +les +|toutes +les +|l[ae] +|l'|les +|ma +|mon +|notre +|ce +|cette +|le +|the +)?"
# Coordination right after a zone: "dans le salon ET LA cuisine", "au salon, la chambre".
_COORD = r"(?:,|et|ou|puis|and)"
# What NEGATES the following zone: "pas dans la chambre", "sauf la cuisine".
_NEG = r"(?:mais +pas|pas|sauf|excepté|hormis|hors)"


def _fold(s: str) -> str:
    """Fold accents/case WITHOUT changing length ("É" -> "e"). Positions found on
    the folded text are therefore valid on the original, which lets us hand the
    model the original utterance (accents, case, "Björk") minus the zone mentions."""
    out = []
    for ch in s or "":
        d = unicodedata.normalize("NFKD", ch)
        base = next((c for c in d if not unicodedata.combining(c)), ch)
        low = base.lower()
        out.append(low if len(low) == 1 else base)
    return "".join(out)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", _fold(s)).strip()


@dataclass
class Vocabulary:
    root: str
    aliases: dict[str, list[str]]           # zone id -> French aliases, without preposition
    labels: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, cfg: dict | None) -> "Vocabulary":
        """Build from {"root": ..., "aliases": {...}, "labels": {...}}; falls back
        to the built-in table when `cfg` has no aliases."""
        cfg = cfg or {}
        aliases = cfg.get("aliases")
        if isinstance(aliases, dict) and aliases:
            merged = {str(k): [str(a) for a in (v or [])] for k, v in aliases.items()}
            root = str(cfg.get("root") or FALLBACK_ROOT)
        else:
            merged = {k: list(v) for k, v in FALLBACK_ALIASES.items()}
            root = FALLBACK_ROOT
        for zid in list(merged):               # the id itself is always an alias ("salon")
            if zid not in merged[zid]:
                merged[zid].append(zid)
        return cls(root=root, aliases=merged, labels=dict(cfg.get("labels") or {}))

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Vocabulary":
        p = Path(path) if path else DEFAULT_VOCAB_PATH
        return cls.from_dict(json.loads(p.read_text(encoding="utf-8")) if p.exists() else None)

    def _table(self) -> list[tuple[str, str]]:
        """(normalised alias, id), LONGEST first ("chambre à coucher" before "chambre")."""
        out = []
        for zid, als in self.aliases.items():
            for a in als:
                n = _norm(a)
                # drop a leading article: the pattern adds its own
                n = re.sub(r"^(?:l'|le |la |les |tout l'|toute la |tous les |toutes les )", "", n)
                if n:
                    out.append((n, zid))
        out.sort(key=lambda t: -len(t[0]))
        return out


@dataclass
class Extraction:
    zones: list[str] | None          # None = nothing named = the whole home
    text: str                        # the utterance without the zone mentions
    excluded: list[str]
    volume_level: int | None
    everywhere: bool
    volume_direction: str | None = None   # "up" | "down" | None


def extract(text: str, vocab: Vocabulary) -> Extraction:
    n = _fold(text)                       # same length as `text`: positions carry over
    table = vocab._table()
    alt = "|".join(re.escape(a) for a, _ in table)
    if not alt:
        return Extraction(None, text, [], _volume(n), False, _direction(n))
    by_alias = {a: z for a, z in table}

    found: list[str] = []
    excluded: list[str] = []
    spans: list[tuple[int, int]] = []
    everywhere = False

    # 1. negations first: "pas dans la chambre"
    for m in re.finditer(rf"\b{_NEG}\s+(?:{_PREP}\s+)?{_ART}({alt})\b", n):
        zid = by_alias[m.group(1)]
        if zid == vocab.root:
            continue
        if zid not in excluded:
            excluded.append(zid)
        spans.append(m.span())

    # 2. anchored mentions ("dans le salon", "au bureau", "partout"),
    #    then their coordinations ("... et la cuisine", "..., la chambre")
    def _take(zid: str) -> None:
        nonlocal everywhere
        if zid == vocab.root:
            everywhere = True
        elif zid not in found and zid not in excluded:
            found.append(zid)

    for m in re.finditer(rf"\b{_PREP}\s+{_ART}({alt})\b|\b(partout|everywhere)\b", n):
        if any(s <= m.start() < e for s, e in spans):
            continue                              # already consumed by a negation
        alias = m.group(1) or m.group(2)
        zid = by_alias.get(alias, vocab.root if alias in ("partout", "everywhere") else None)
        if zid is None:
            continue
        spans.append(m.span())
        _take(zid)
        end = m.end()
        while True:
            c = re.match(rf"\s*{_COORD}\s+(?:{_PREP}\s+)?{_ART}({alt})\b", n[end:])
            if not c:
                break
            spans.append((end + c.start(), end + c.end()))
            _take(by_alias[c.group(1)])
            end += c.end()

    # 3. the ORIGINAL utterance without those fragments
    rest = text
    for s, e in sorted(spans, reverse=True):
        rest = rest[:s] + " " + rest[e:]
    rest = re.sub(r"\s+", " ", rest).strip(" ,;")
    rest = re.sub(r"\s+([,.?!])", r"\1", rest)

    zones: list[str] | None
    if everywhere:
        zones = None                              # the root absorbs everything (A03, Z04)
    elif found:
        zones = found
    else:
        zones = None
    return Extraction(zones, rest, excluded, _volume(n), everywhere, _direction(n))


def _volume(n: str) -> int | None:
    """"à 30 %", "le volume à 70", "20 pour cent" -> 30 / 70 / 20; otherwise None."""
    m = re.search(r"\b(\d{1,3})\s*(?:%|pour ?cent)", n)
    if not m:
        m = re.search(r"\b(?:volume|son)\s+(?:à|a|sur)\s+(\d{1,3})\b", n)
    if not m:
        m = re.search(r"\b(?:à|a)\s+(\d{1,3})\s*$", n)
    if not m:
        return None
    return max(0, min(100, int(m.group(1))))


_UP = r"\b(?:monte|augmente|plus fort|mets? plus|pousse le son|trop bas|pas assez fort|un peu plus)\b"
_DOWN = r"\b(?:baisse|diminue|réduis|reduis|moins fort|trop fort|trop haut|un peu moins|ça hurle|ca hurle)\b"


def _direction(n: str) -> str | None:
    """"monte un peu le son" -> up; "moins fort", "c'est trop fort" -> down."""
    if re.search(_DOWN, n):
        return "down"
    if re.search(_UP, n):
        return "up"
    return None
