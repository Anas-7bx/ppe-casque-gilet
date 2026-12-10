"""Étape 10 (règle casque + gilet, modèle E5) — Lancer : python -m pytest -q"""
from collections import namedtuple

from src.compliance import evaluate, uses_vest

Det = namedtuple("Det", "box score name")
PERSON = Det((100, 100, 200, 400), 0.9, "person")    # 100 px de large, 300 px de haut
HELMET_ON = Det((130, 85, 170, 125), 0.9, "helmet")  # centre à y=105 : zone tête
VEST_ON = Det((110, 170, 190, 280), 0.85, "vest")    # centre à y=225 (42 % de la hauteur) : zone torse
IMG = (480, 640)


def test_casque_et_gilet_conforme():
    workers, summary = evaluate([PERSON, HELMET_ON, VEST_ON], IMG, need_vest=True)
    assert workers[0].status == "CONFORME" and workers[0].reason == "casque + gilet"
    assert summary["sans_gilet"] == 0 and summary["taux_conformite"] == 1.0


def test_casque_sans_gilet_non_conforme():
    workers, summary = evaluate([PERSON, HELMET_ON], IMG, need_vest=True)
    assert workers[0].status == "NON_CONFORME" and workers[0].reason == "sans gilet"
    assert summary["sans_gilet"] == 1 and summary["sans_casque"] == 0


def test_gilet_sans_casque_non_conforme():
    workers, _ = evaluate([PERSON, VEST_ON], IMG, need_vest=True)
    assert workers[0].status == "NON_CONFORME" and workers[0].reason == "sans casque"


def test_ni_casque_ni_gilet():
    workers, summary = evaluate([PERSON], IMG, need_vest=True)
    assert workers[0].reason == "sans casque ni gilet"
    assert summary["sans_casque"] == 1 and summary["sans_gilet"] == 1


def test_gilet_tenu_a_la_main_ignore():
    in_hand = Det((140, 310, 200, 370), 0.9, "vest")  # à 80 % de la hauteur : hors zone torse
    workers, _ = evaluate([PERSON, HELMET_ON, in_hand], IMG, need_vest=True)
    assert len(workers) == 1 and workers[0].reason == "sans gilet"


def test_casque_seul_et_gilet_meme_travailleur_virtuel():
    workers, _ = evaluate([HELMET_ON, VEST_ON], IMG, need_vest=True)
    assert len(workers) == 1 and workers[0].virtual
    assert workers[0].status == "CONFORME"


def test_gilet_seul_cree_travailleur_virtuel_sans_casque():
    vest = Det((300, 200, 380, 300), 0.8, "vest")
    workers, _ = evaluate([vest], IMG, need_vest=True)
    assert len(workers) == 1 and workers[0].virtual
    assert workers[0].status == "NON_CONFORME" and workers[0].reason == "sans casque"


def test_un_gilet_va_a_une_seule_personne():
    p1 = Det((100, 100, 200, 400), 0.9, "person")
    p2 = Det((170, 100, 270, 400), 0.9, "person")
    vest = Det((160, 170, 220, 280), 0.9, "vest")  # recouvre plus p2 que p1
    workers, _ = evaluate([p1, p2, vest], IMG, need_vest=True)
    assert workers[0].vest == 0 and workers[1].vest > 0


def test_torse_hors_champ_indetermine():
    shoulders = Det((100, 330, 260, 480), 0.9, "person")  # coupée par le bas : tête et épaules
    helmet = Det((160, 320, 200, 355), 0.9, "helmet")
    workers, _ = evaluate([shoulders, helmet], IMG, need_vest=True)
    assert workers[0].status == "INDETERMINE" and workers[0].reason == "torse hors champ"


def test_tete_hors_champ_indetermine():
    cut = Det((100, 0, 200, 300), 0.9, "person")
    vest = Det((110, 70, 190, 180), 0.9, "vest")
    workers, _ = evaluate([cut, vest], IMG, need_vest=True)
    assert workers[0].status == "INDETERMINE" and workers[0].reason == "tete hors champ"


def test_modele_sans_gilet_regle_casque_seul():
    workers, summary = evaluate([PERSON, HELMET_ON, VEST_ON], IMG)  # need_vest=False (E1)
    assert workers[0].status == "CONFORME" and workers[0].reason == "casque"
    assert "sans_gilet" not in summary


def test_uses_vest_lit_les_classes_du_modele():
    class Modele:
        def __init__(self, names):
            self.names = names
    assert uses_vest(Modele({0: "helmet", 1: "vest", 2: "person"}))
    assert not uses_vest(Modele({0: "helmet", 1: "head", 2: "person"}))
