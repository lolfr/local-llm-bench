import pytest

from llmbench.zone_extract import Vocabulary, extract

V = Vocabulary.load()


@pytest.mark.parametrize("utterance, zones, everywhere", [
    ("Un peu de Chopin, mais pas dans la chambre, dans le bureau", ["bureau"], False),   # Z06 negation
    ("Fais tourner Daft Punk partout", None, True),                                     # A03
    ("Du Nirvana dans toute la maison", None, True),                                    # Z04
    ("Mets Jolene dans le salon et dans la cuisine", ["salon", "cuisine"], False),       # Z03
    ("Monte un peu le son dans le salon", ["salon"], False),                            # V02
    ("C'est trop fort dans la chambre", ["chambre"], False),                            # V04
    ("Joue du Björk dans la chambre à coucher", ["chambre"], False),                    # longest alias first
    ("Mets Jolene dans le séjour", ["salon"], False),                                   # alias
    ("Play some jazz in the kitchen", ["cuisine"], False),                              # English alias
    ("Mets Chambre avec vue", None, False),                                             # unanchored word
    ("Mets de la musique classique sur la terrasse", None, False),                      # not in vocabulary
])
def test_zones(utterance, zones, everywhere):
    zx = extract(utterance, V)
    assert zx.zones == zones
    assert zx.everywhere is everywhere


def test_text_keeps_original_accents_minus_zone_mentions():
    zx = extract("Joue du Björk dans la chambre à coucher", V)
    assert zx.text == "Joue du Björk"


@pytest.mark.parametrize("utterance, level, direction", [
    ("Mets le volume à 30 %", 30, None),
    ("Monte un peu le son dans le salon", None, "up"),
    ("C'est trop fort dans la chambre", None, "down"),
    ("Moins fort", None, "down"),
    ("Mets le son à 250", 100, None),
    ("Mets Take Five", None, None),
])
def test_volume(utterance, level, direction):
    zx = extract(utterance, V)
    assert zx.volume_level == level
    assert zx.volume_direction == direction


def test_custom_vocabulary():
    v = Vocabulary.from_dict({"root": "flat", "aliases": {"flat": ["partout"], "garage": ["atelier"]}})
    assert extract("Du rock dans le garage", v).zones == ["garage"]      # id is always an alias
    assert extract("Du rock dans l'atelier", v).zones == ["garage"]
    assert extract("Du rock partout", v).everywhere
