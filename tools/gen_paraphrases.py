#!/usr/bin/env python3
"""Paraphrase corpus by REGISTER: an intent x register grid.

  python3 tools/gen_paraphrases.py > data/paraphrases.jsonl

Purpose: the 63 reference cases are written in a single voice (one author). This
grid measures robustness to *register* (polite, elliptic, hesitant, child-like,
slang...). It is synthetic: it does NOT simulate the diversity of real people.
Real utterances collected from other speakers go in EXTRA_REAL.

Accents are deliberately missing in many sentences: that is how people type.
"""
import json
import sys

REGISTERS = ["direct", "poli", "question", "elliptique", "hesitant",
             "indirect", "simplifie", "enfantin", "familier"]

# id -> (expect, {register: sentence})
INTENTS = {
"ART": ({"action": "play", "kind": "artist", "query": ["nina simone"], "zones": ["salon"]}, {
 "direct": "Mets du Nina Simone dans le salon",
 "poli": "Est-ce que tu pourrais mettre du Nina Simone dans le salon s'il te plaît",
 "question": "Tu peux me passer du Nina Simone au salon ?",
 "elliptique": "Nina Simone, salon",
 "hesitant": "euh mets... enfin du Nina Simone dans le salon quoi",
 "indirect": "J'aimerais bien ecouter du Nina Simone au salon",
 "simplifie": "musique Nina Simone salon",
 "enfantin": "Je veux du Nina Simone dans le salon !",
 "familier": "Balance du Nina Simone au salon"}),
"ART2": ({"action": "play", "kind": "artist", "query": ["miles davis"]}, {
 "direct": "Mets du Miles Davis",
 "poli": "Pourrais-tu mettre du Miles Davis s'il te plaît",
 "question": "Tu peux mettre du Miles Davis ?",
 "elliptique": "du Miles Davis",
 "hesitant": "euh... du Miles Davis je crois",
 "indirect": "J'ai envie de Miles Davis la",
 "simplifie": "jouer Miles Davis",
 "enfantin": "Je veux du Miles Davis !",
 "familier": "Envoie du Miles Davis"}),
"SON": ({"action": "play", "kind": "song", "query": ["jolene"], "zones": ["cuisine"]}, {
 "direct": "Joue Jolene dans la cuisine",
 "poli": "Est-ce que tu pourrais jouer Jolene dans la cuisine s'il te plaît",
 "question": "Tu peux jouer Jolene dans la cuisine ?",
 "elliptique": "Jolene, cuisine",
 "hesitant": "euh... joue Jolene dans la cuisine je pense",
 "indirect": "J'aimerais entendre Jolene dans la cuisine",
 "simplifie": "chanson Jolene cuisine",
 "enfantin": "Je veux Jolene dans la cuisine !",
 "familier": "Balance Jolene a la cuisine"}),
"ALB": ({"action": "play", "kind": "album", "query": ["kind of blue"]}, {
 "direct": "Mets l'album Kind of Blue",
 "poli": "Pourrais-tu mettre l'album Kind of Blue s'il te plaît",
 "question": "Tu peux mettre l'album Kind of Blue ?",
 "elliptique": "album Kind of Blue",
 "hesitant": "euh... l'album Kind of Blue voila",
 "indirect": "J'aimerais reecouter l'album Kind of Blue",
 "simplifie": "album Kind of Blue",
 "enfantin": "Je veux l'album Kind of Blue !",
 "familier": "Envoie l'album Kind of Blue"}),
"GEN": ({"action": "play", "kind": "genre", "query": ["jazz"]}, {
 "direct": "Mets du jazz",
 "poli": "Est-ce que tu pourrais mettre du jazz s'il te plaît",
 "question": "Tu peux mettre du jazz ?",
 "elliptique": "du jazz",
 "hesitant": "euh... du jazz je pense",
 "indirect": "J'aimerais bien du jazz",
 "simplifie": "toi mettre jazz",
 "enfantin": "Je veux du jazz !",
 "familier": "Balance du jazz"}),
"GEN2": ({"action": "play", "kind": "genre", "query": ["rock"], "zones": ["chambre"]}, {
 "direct": "Mets du rock dans la chambre",
 "poli": "Pourrais-tu mettre du rock dans la chambre s'il te plaît",
 "question": "Tu peux mettre du rock dans la chambre ?",
 "elliptique": "du rock, chambre",
 "hesitant": "euh... du rock dans la chambre plutot",
 "indirect": "J'aimerais du rock dans la chambre",
 "simplifie": "rock chambre",
 "enfantin": "Je veux du rock dans la chambre !",
 "familier": "Envoie du rock dans la chambre"}),
"MOO": ({"action": "play", "kind": "mood", "mood": "detente"}, {
 "direct": "Mets quelque chose de calme pour me detendre",
 "poli": "Est-ce que tu pourrais mettre quelque chose de calme pour me detendre",
 "question": "Tu peux mettre un truc calme pour se detendre ?",
 "elliptique": "un truc calme pour se detendre",
 "hesitant": "euh... quelque chose de tranquille pour me detendre",
 "indirect": "J'aimerais me detendre un peu",
 "simplifie": "musique calme detente",
 "enfantin": "Je veux un truc doux pour me detendre !",
 "familier": "Mets un truc peinard pour decompresser"}),
"MOO2": ({"action": "play", "kind": "mood", "mood": "concentration", "zones": ["bureau"]}, {
 "direct": "Mets quelque chose pour me concentrer dans le bureau",
 "poli": "Pourrais-tu mettre quelque chose pour me concentrer dans le bureau",
 "question": "Tu peux mettre un truc pour bosser dans le bureau ?",
 "elliptique": "concentration, bureau",
 "hesitant": "euh... un truc pour me concentrer au bureau",
 "indirect": "J'ai besoin de me concentrer dans le bureau",
 "simplifie": "musique concentration bureau",
 "enfantin": "Je veux de la musique pour travailler dans le bureau !",
 "familier": "File-moi un truc pour bosser au bureau"}),
"VUP": ({"action": "volume"}, {
 "direct": "Monte le son",
 "poli": "Est-ce que tu pourrais monter le son s'il te plaît",
 "question": "Tu peux monter le son ?",
 "elliptique": "plus fort",
 "hesitant": "euh... un peu plus fort la",
 "indirect": "On entend rien",
 "simplifie": "son plus fort",
 "enfantin": "Plus fort !",
 "familier": "Pousse le son"}),
"VDN": ({"action": "volume"}, {
 "direct": "Baisse le son",
 "poli": "Est-ce que tu pourrais baisser le son s'il te plaît",
 "question": "Tu peux baisser le son ?",
 "elliptique": "moins fort",
 "hesitant": "euh... un peu moins fort",
 "indirect": "C'est trop fort la",
 "simplifie": "son moins fort",
 "enfantin": "Moins fort !",
 "familier": "Baisse un peu le son"}),
"STO": ({"action": "stop"}, {
 "direct": "Arrete la musique",
 "poli": "Est-ce que tu pourrais arreter la musique s'il te plaît",
 "question": "Tu peux arreter la musique ?",
 "elliptique": "stop",
 "hesitant": "euh... coupe ca la musique",
 "indirect": "Ca suffit la musique",
 "simplifie": "musique stop",
 "enfantin": "Arrete !",
 "familier": "Eteins la musique"}),
"PAU": ({"action": "pause"}, {
 "direct": "Mets la musique en pause",
 "poli": "Est-ce que tu pourrais mettre la musique en pause",
 "question": "Tu peux mettre en pause ?",
 "elliptique": "pause",
 "hesitant": "euh... pause la musique deux secondes",
 "indirect": "Attends deux secondes la musique",
 "simplifie": "musique pause",
 "enfantin": "Pause !",
 "familier": "Mets sur pause"}),
"NXT": ({"action": "next"}, {
 "direct": "Passe a la chanson suivante",
 "poli": "Est-ce que tu pourrais passer a la chanson suivante",
 "question": "Tu peux mettre la suivante ?",
 "elliptique": "suivant",
 "hesitant": "euh... la suivante plutot",
 "indirect": "J'aime pas cette chanson",
 "simplifie": "chanson suivante",
 "enfantin": "La suivante !",
 "familier": "Zappe cette chanson"}),
"PRV": ({"action": "previous"}, {
 "direct": "Reviens a la chanson precedente",
 "poli": "Est-ce que tu pourrais revenir a la chanson precedente",
 "question": "Tu peux remettre la precedente ?",
 "elliptique": "precedent",
 "hesitant": "euh... reviens en arriere d'une chanson",
 "indirect": "J'aurais bien reecoute celle d'avant",
 "simplifie": "chanson precedente",
 "enfantin": "Celle d'avant !",
 "familier": "Remets celle d'avant"}),
"MOV": ({"action": "move", "zones": ["cuisine"]}, {
 "direct": "Deplace la musique dans la cuisine",
 "poli": "Est-ce que tu pourrais deplacer la musique dans la cuisine",
 "question": "Tu peux envoyer la musique dans la cuisine ?",
 "elliptique": "la musique, cuisine",
 "hesitant": "euh... mets ca dans la cuisine plutot",
 "indirect": "Je vais en cuisine, fais suivre la musique",
 "simplifie": "musique vers cuisine",
 "enfantin": "La musique dans la cuisine !",
 "familier": "Bascule le son en cuisine"}),
}

# Real utterances collected from other speakers.
# Format: ("id", "register", "sentence", expect_dict)
EXTRA_REAL: list = []


def build() -> list[dict]:
    out = []
    for iid, (exp, sentences) in INTENTS.items():
        for reg in REGISTERS:
            s = sentences.get(reg)
            if s:
                out.append({"id": f"P-{iid}-{reg[:4]}", "cat": reg, "utterance": s, "expect": exp})
    for iid, reg, s, exp in EXTRA_REAL:
        out.append({"id": f"R-{iid}-{reg[:4]}", "cat": reg, "utterance": s, "expect": exp, "source": "real"})
    return out


def main() -> None:
    out = build()
    for o in out:
        print(json.dumps(o, ensure_ascii=False))
    print(f"# {len(out)} cases, {len(INTENTS)} intents x {len(REGISTERS)} registers"
          f" (+{len(EXTRA_REAL)} real)", file=sys.stderr)


if __name__ == "__main__":
    main()
