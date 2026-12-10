"""Étapes 10 et 15 — Dessine casques, têtes nues, gilets, le statut de chaque travailleur et un résumé."""
import cv2

# Couleurs BGR : vert, rouge, gris
COLORS = {"CONFORME": (60, 180, 75), "NON_CONFORME": (40, 40, 220), "INDETERMINE": (160, 160, 160)}
# Les polices d'OpenCV n'ont pas d'accents : libellés sans accent
LABELS = {"CONFORME": "Conforme", "NON_CONFORME": "Non conforme", "INDETERMINE": "Indetermine"}
OBJ_COLORS = {"helmet": (255, 255, 0), "head": (0, 0, 255), "vest": (0, 140, 255)}  # cyan, rouge, orange


def put_label(img, text, x, y, color):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    x, y = max(0, min(x, img.shape[1] - tw - 6)), max(th + 6, y)  # reste dans l'image
    cv2.rectangle(img, (x, y - th - 6), (x + tw + 6, y), color, -1)
    cv2.putText(img, text, (x + 3, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def draw(img, detections, workers, summary):
    out = img.copy()
    for d in detections:  # casques, têtes et gilets : trait fin
        if d.name in OBJ_COLORS:
            x1, y1, x2, y2 = map(int, d.box)
            cv2.rectangle(out, (x1, y1), (x2, y2), OBJ_COLORS[d.name], 1)
    for w in workers:  # travailleurs : trait épais, couleur du statut
        x1, y1, x2, y2 = map(int, w.box)
        cv2.rectangle(out, (x1, y1), (x2, y2), COLORS[w.status], 2)
        put_label(out, f"{LABELS[w.status]} | {w.reason}", x1, y1, COLORS[w.status])

    taux = summary["taux_conformite"]
    banner = (f"{summary['travailleurs']} travailleurs | {summary['CONFORME']} conformes | "
              f"taux {'-' if taux is None else f'{taux:.0%}'}")
    if "sans_gilet" in summary:  # modèle casque + gilet
        banner += f" | sans casque {summary['sans_casque']} | sans gilet {summary['sans_gilet']}"
    cv2.rectangle(out, (0, 0), (out.shape[1], 26), (30, 30, 30), -1)
    cv2.putText(out, banner, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out
