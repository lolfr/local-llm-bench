"""What the assistant does around the model, in the production pipeline (schema v4).

Two modes are supported by the runner:

* ``raw`` (schemas v1-v3, the original protocol): the model sees the full schema
  (including zones and volume fields) and its arguments are scored as-is.
* ``production`` (schema v4): zones, volume level and volume direction are
  extracted deterministically BEFORE the model (llmbench.zone_extract) and
  removed from the schema; the model's output is then post-processed by
  :func:`derive`. Scoring is done on the COMBINED result (extractor + model +
  derivation), because that is what actually reaches the music player.
"""
from __future__ import annotations

import re

from .zone_extract import Extraction

# A pronoun is not content. "Envoie ÇA dans la cuisine", "mets LA MÊME CHOSE",
# "reprends LA LECTURE": the model sometimes puts a `kind` on a pronoun; without
# real content we move or resume instead of searching.
PRONOUNS = {"ça", "ca", "cela", "la même chose", "la meme chose", "pareil", "la lecture", "la musique",
            "le morceau", "la chanson", "le son", "ce morceau", "cette chanson", "le truc"}

# French partitive prefixes the model tends to copy into the query ("du Björk").
PARTITIVES = ("un peu de l'", "un peu de la ", "un peu de ", "un peu d'", "de la ", "de l'", "des ", "du ", "d'")


def derive(args: dict | None, zx: Extraction) -> dict | None:
    """Combine the model's arguments with the deterministic extraction.

    * zones / volume_level / volume_direction come from the extractor;
    * `play` without content becomes `move` (zones named) or `resume` (nothing named);
    * conversely a `move`/`resume` that carries real content is a `play`;
    * a "ghost" artist equal to the query is dropped;
    * a leading French partitive is stripped from the query.
    """
    if args is None:
        return None
    out = dict(args)
    if zx.everywhere:
        out["zones"] = ["partout"]            # protocol convention for "the whole home"
    elif zx.zones:
        out["zones"] = list(zx.zones)
    else:
        out.pop("zones", None)
    if zx.volume_level is not None:
        out["volume_level"] = zx.volume_level
    if zx.volume_direction:
        out["volume_direction"] = zx.volume_direction

    def _q() -> str:
        return (out.get("query") or "").strip().lower()

    # `play` with nothing to look up: the absence of KIND decides, not of query
    # ("Envoie ça dans la cuisine" has query "ça").
    if out.get("action") == "play" and (not out.get("kind") or _q() in PRONOUNS):
        out["action"] = "move" if zx.zones else "resume"
        out.pop("kind", None)
        out.pop("query", None)
    # ...and the other way round: a move/resume carrying CONTENT is a play.
    if out.get("action") in ("move", "resume") and out.get("kind") and _q() not in PRONOUNS and out.get("query"):
        out["action"] = "play"
    if out.get("action") == "move" and not zx.zones:
        out["action"] = "resume"
    # ghost artist: equal to the query, or the placeholder "X" from the schema examples
    a = (out.get("artist") or "").strip()
    if a and (a.lower() == _q() or re.fullmatch(r"(du|de la|de l'|des) ?x", a.lower())):
        out.pop("artist", None)
    q = out.get("query")
    if isinstance(q, str):
        for pfx in PARTITIVES:
            if q.lower().startswith(pfx) and len(q) > len(pfx) + 1:
                out["query"] = q[len(pfx):].strip()
                break
    return out
