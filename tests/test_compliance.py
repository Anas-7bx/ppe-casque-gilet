"""Étape 10 — Tests de la règle de conformité. Lancer : python -m pytest -q"""
from collections import namedtuple

from src.compliance import evaluate

Det = namedtuple("Det", "box score name")
PERSON = Det((100, 100, 200, 400), 0.9, "person")    # 100 px de large, 300 px de haut
HELMET_ON = Det((130, 85, 170, 125), 0.9, "helmet")  # centre à y=105 : dans la zone tête
HEAD_BARE = Det((130, 95, 170, 135), 0.8, "head")


def test_casque_porte_conforme():
    workers, summary = evaluate([PERSON, HELMET_ON])
    assert workers[0].status == "CONFORME"
    assert summary["taux_conformite"] == 1.0


def test_tete_nue_non_conforme():
    workers, _ = evaluate([PERSON, HEAD_BARE])
    assert workers[0].status == "NON_CONFORME"


def test_personne_sans_casque_non_conforme():
    workers, summary = evaluate([PERSON])
    assert workers[0].status == "NON_CONFORME"
    assert summary["taux_conformite"] == 0.0


def test_casque_seul_cree_travailleur_virtuel():
    workers, _ = evaluate([HELMET_ON], img_shape=(480, 640))
    assert len(workers) == 1 and workers[0].virtual and workers[0].status == "CONFORME"


def test_tete_seule_cree_travailleur_virtuel():
    workers, _ = evaluate([HEAD_BARE], img_shape=(480, 640))
    assert len(workers) == 1 and workers[0].virtual and workers[0].status == "NON_CONFORME"


def test_casque_tenu_a_la_main_ignore():
    in_hand = Det((180, 250, 220, 290), 0.9, "helmet")  # à mi-hauteur : hors zone tête
    workers, _ = evaluate([PERSON, in_hand])
    assert len(workers) == 1 and workers[0].status == "NON_CONFORME"


def test_casque_va_a_un_seul_travailleur():
    right = Det((180, 100, 280, 400), 0.9, "person")
    workers, summary = evaluate([PERSON, right, HELMET_ON])
    assert [w.status for w in workers] == ["CONFORME", "NON_CONFORME"]
    assert summary["taux_conformite"] == 0.5


def test_casque_et_tete_sur_la_meme_tete_meilleur_score_gagne():
    doubt = Det((130, 90, 170, 130), 0.4, "head")  # même tête, score plus faible
    workers, _ = evaluate([PERSON, HELMET_ON, doubt])
    assert workers[0].status == "CONFORME"


def test_tete_hors_champ_indetermine():
    cut = Det((100, 0, 200, 300), 0.9, "person")  # collée au bord haut de l'image
    workers, summary = evaluate([cut])
    assert workers[0].status == "INDETERMINE"
    assert summary["taux_conformite"] is None
