"""Étapes 10 et 15 — Règle de conformité : casque sur la tête et, si le modèle connaît les gilets,
gilet sur le torse.

Deux familles de modèles :
- E1 (Hard Hat Workers) : helmet, head, person -> on vérifie le casque ;
- E5 (Construction Site Safety) : helmet, vest, person -> on vérifie le casque ET le gilet.

Le module ne dépend que des détections (objets avec .box, .score, .name) :
il se teste sans modèle ni image.
"""
from dataclasses import dataclass

HEAD_ZONE = (-0.10, 0.30)   # bande de la tête, en fraction de la hauteur de la personne
TORSO_ZONE = (0.20, 0.70)   # bande du torse, où doit se trouver le gilet
MIN_OVERLAP = 0.5           # part de l'objet qui doit être dans la personne
STATUSES = ("CONFORME", "NON_CONFORME", "INDETERMINE")


@dataclass
class Worker:
    box: tuple                 # boîte affichée, bornée à l'image
    score: float
    helmet: float = 0.0        # score du casque rattaché (0 = aucun casque vu)
    bare_head: float = 0.0     # score de la tête nue rattachée (0 = aucune tête nue vue)
    vest: float = 0.0          # score du gilet rattaché (0 = aucun gilet vu)
    status: str = "INDETERMINE"
    reason: str = ""           # explication courte, sans accent (les polices d'OpenCV n'en ont pas)
    virtual: bool = False      # déduit d'un casque, d'une tête ou d'un gilet sans personne détectée
    body: tuple = None         # corps entier estimé (peut dépasser de l'image) : sert aux zones

    def __post_init__(self):
        if self.body is None:
            self.body = self.box


def uses_vest(detector):
    """Vrai si le modèle détecte la classe vest : la règle exige alors casque ET gilet."""
    return "vest" in getattr(detector, "names", {}).values()


def overlap_ratio(item, person):
    """Aire(objet ∩ personne) / aire(objet) : 1 = l'objet est entièrement dans la personne."""
    ix1, iy1 = max(item[0], person[0]), max(item[1], person[1])
    ix2, iy2 = min(item[2], person[2]), min(item[3], person[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area = (item[2] - item[0]) * (item[3] - item[1])
    return inter / area if area > 0 else 0.0


def in_zone(item, person, zone):
    """Le centre de l'objet est-il dans la bande `zone` (fractions de la hauteur de la personne) ?"""
    cx, cy = (item[0] + item[2]) / 2, (item[1] + item[3]) / 2
    h = person[3] - person[1]
    rel_y = (cy - person[1]) / h if h > 0 else -1
    return person[0] <= cx <= person[2] and zone[0] <= rel_y <= zone[1]


def in_head_zone(item, person):
    return in_zone(item, person, HEAD_ZONE)


def assign(items, workers, attr, zone=HEAD_ZONE):
    """Chaque objet va à UN travailleur : celui, valide, avec qui il se recouvre le plus.
    On garde le meilleur score. Retourne les objets qui n'ont trouvé personne."""
    orphans = []
    for item in items:
        best, best_ov = None, 0.0
        for w in workers:
            ov = overlap_ratio(item.box, w.body)
            if in_zone(item.box, w.body, zone) and ov >= MIN_OVERLAP and ov > best_ov:
                best, best_ov = w, ov
        if best is None:
            orphans.append(item)
        else:
            setattr(best, attr, max(getattr(best, attr), item.score))
    return orphans


def clip_box(box, img_shape=None):
    if img_shape is None:
        return tuple(box)
    H, W = img_shape[:2]
    return (max(0, box[0]), max(0, box[1]), min(W, box[2]), min(H, box[3]))


def body_from_head(head_box):
    """Corps caché sous une tête : une tête ~ 1/7 de la hauteur et 1/3 de la largeur du corps."""
    x1, y1, x2, y2 = head_box
    w, h = x2 - x1, y2 - y1
    return (x1 - w, y1, x2 + w, y1 + 7 * h)


def body_from_vest(vest_box):
    """Corps autour d'un gilet : le gilet couvre ~ 40 % de la hauteur, à partir de 20 % du haut."""
    x1, y1, x2, y2 = vest_box
    w, h = x2 - x1, y2 - y1
    return (x1 - 0.15 * w, y1 - 0.5 * h, x2 + 0.15 * w, y1 + 2.0 * h)


def virtual_box(head_box, img_shape=None):
    return clip_box(body_from_head(head_box), img_shape)


def torso_visible(w, img_shape, edge_px=2):
    """Peut-on voir le torse ? Sinon l'absence de gilet ne prouve rien."""
    if img_shape is None:
        return True
    H = img_shape[0]
    x1, y1, x2, y2 = w.body
    if w.virtual:  # corps estimé : milieu du torse dans l'image ?
        return y1 + 0.45 * (y2 - y1) < H - edge_px
    cut_at_bottom = y2 >= H - edge_px
    return not (cut_at_bottom and (y2 - y1) < (x2 - x1))  # seulement tête et épaules visibles


def decide(w, need_vest, img_shape=None, edge_px=2):
    """Donne au travailleur son statut et sa raison."""
    if w.helmet > 0 and w.helmet >= w.bare_head:
        casque = "ok"            # casque vu (et plus sûr qu'une tête nue)
    elif w.bare_head > 0:
        casque = "tete nue"
    elif w.body[1] <= edge_px:
        casque = "inconnu"       # tête hors champ : on ne juge pas
    else:
        casque = "absent"        # tête visible mais aucun casque détecté

    if not need_vest:  # modèle sans gilet (E1) : casque seul
        if casque == "ok":
            w.status, w.reason = "CONFORME", "casque"
        elif casque == "inconnu":
            w.status, w.reason = "INDETERMINE", "tete hors champ"
        else:
            w.status, w.reason = "NON_CONFORME", "tete nue" if casque == "tete nue" else "sans casque"
        return

    if w.vest > 0:
        gilet = "ok"
    elif torso_visible(w, img_shape, edge_px):
        gilet = "absent"
    else:
        gilet = "inconnu"

    missing = (["casque"] if casque in ("absent", "tete nue") else []) + (["gilet"] if gilet == "absent" else [])
    if missing:  # une absence vue suffit : non conforme
        w.status, w.reason = "NON_CONFORME", "sans " + " ni ".join(missing)
    elif casque == "ok" and gilet == "ok":
        w.status, w.reason = "CONFORME", "casque + gilet"
    else:
        w.status = "INDETERMINE"
        w.reason = "tete hors champ" if casque == "inconnu" else "torse hors champ"


def evaluate(detections, img_shape=None, edge_px=2, need_vest=False):
    """Calcule le statut de chaque travailleur et un résumé pour l'image.
    need_vest=True (modèle avec la classe vest) : conforme = casque ET gilet."""
    workers = [Worker(d.box, d.score) for d in detections if d.name == "person"]
    detected = list(workers)

    # 1. Casques et têtes nues : zone tête
    for kind, attr in (("helmet", "helmet"), ("head", "bare_head")):
        items = [d for d in detections if d.name == kind]
        for item in assign(items, workers, attr, HEAD_ZONE):
            if any(overlap_ratio(item.box, w.box) > 0.3 for w in detected):
                continue  # dans une personne mais hors zone tête (casque à la main)
            body = body_from_head(item.box)
            worker = Worker(clip_box(body, img_shape), item.score, virtual=True, body=body)
            setattr(worker, attr, item.score)
            workers.append(worker)

    # 2. Gilets : zone torse
    if need_vest:
        vests = [d for d in detections if d.name == "vest"]
        for item in assign(vests, workers, "vest", TORSO_ZONE):
            near = max(workers, key=lambda w: overlap_ratio(item.box, w.body), default=None)
            if near is not None and overlap_ratio(item.box, near.body) > 0.3:
                if near.virtual:  # corps seulement estimé : on accepte le gilet
                    near.vest = max(near.vest, item.score)
                continue  # personne détectée, gilet hors torse (tenu à la main)
            body = body_from_vest(item.box)
            workers.append(Worker(clip_box(body, img_shape), item.score, vest=item.score,
                                  virtual=True, body=body))

    for w in workers:
        decide(w, need_vest, img_shape, edge_px)

    counts = {s: sum(w.status == s for w in workers) for s in STATUSES}
    judged = len(workers) - counts["INDETERMINE"]
    summary = {"travailleurs": len(workers), **counts,
               "taux_conformite": round(counts["CONFORME"] / judged, 3) if judged else None}
    if need_vest:
        summary["sans_casque"] = sum(w.status == "NON_CONFORME" and "casque" in w.reason for w in workers)
        summary["sans_gilet"] = sum(w.status == "NON_CONFORME" and "gilet" in w.reason for w in workers)
    return workers, summary
