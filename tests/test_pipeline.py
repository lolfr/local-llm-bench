from llmbench.pipeline import derive
from llmbench.zone_extract import Vocabulary, extract

V = Vocabulary.load()


def d(args, utterance):
    return derive(args, extract(utterance, V))


def test_zones_and_volume_come_from_the_extractor_not_the_model():
    out = d({"action": "volume", "zones": ["partout"]}, "Monte un peu le son dans le salon")
    assert out == {"action": "volume", "zones": ["salon"], "volume_direction": "up"}


def test_everywhere_maps_to_protocol_convention():
    assert d({"action": "play", "kind": "artist", "query": "Daft Punk"},
             "Fais tourner Daft Punk partout")["zones"] == ["partout"]


def test_play_without_content_becomes_move_or_resume():
    assert d({"action": "play", "query": "ça"}, "Envoie ça dans la cuisine")["action"] == "move"
    assert d({"action": "play"}, "Reprends")["action"] == "resume"


def test_pronoun_with_kind_is_not_content():
    out = d({"action": "play", "kind": "song", "query": "la même chose"}, "Mets la même chose dans le salon aussi")
    assert out == {"action": "move", "zones": ["salon"]}


def test_move_with_real_content_is_a_play():
    out = d({"action": "move", "kind": "song", "query": "Jolene"}, "Mets Jolene dans le salon et dans la cuisine")
    assert out["action"] == "play" and out["zones"] == ["salon", "cuisine"]


def test_move_without_named_zone_is_resume():
    assert d({"action": "move"}, "Remets la musique")["action"] == "resume"


def test_partitive_stripped_and_ghost_artist_dropped():
    out = d({"action": "play", "kind": "artist", "query": "du Björk", "artist": "du Björk"}, "Joue du Björk")
    assert out["query"] == "Björk" and "artist" not in out


def test_none_stays_none():
    assert d(None, "Quelle heure est-il ?") is None
