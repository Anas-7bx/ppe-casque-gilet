"""Étapes 13 et 15 — EPI Vision : démo web du contrôle des EPI (photo, vidéo, webcam, bilan).

Casque seul ou casque + gilet selon le modèle choisi. Lancer depuis la racine du projet :
    python -m streamlit run app/streamlit_app.py
Couleurs et polices : .streamlit/config.toml
"""
import base64
import hashlib
import html
import json
import random
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1]))   # pour importer src
from src.compliance import evaluate, uses_vest  # noqa: E402
from src.detector import OnnxDetector  # noqa: E402
from src.draw import draw  # noqa: E402
from src.video import Mp4Writer, analyse_frame, process_video, summarize  # noqa: E402

STATUT = {"CONFORME": "Conforme", "NON_CONFORME": "Non conforme", "INDETERMINE": "Indéterminé"}
TON = {"CONFORME": "ok", "NON_CONFORME": "ko", "INDETERMINE": "na"}
# les raisons de src/compliance.py sont sans accent (OpenCV) : version lisible pour l'interface
RAISONS = {"casque": "Casque porté",
           "casque + gilet": "Casque et gilet portés",
           "sans casque": "Casque manquant",
           "sans gilet": "Gilet manquant",
           "sans casque ni gilet": "Casque et gilet manquants",
           "tete nue": "Tête nue visible",
           "tete hors champ": "Tête hors de l'image : casque impossible à juger",
           "torse hors champ": "Torse hors de l'image : gilet impossible à juger"}
NOMS = {"helmet": "casque", "vest": "gilet", "person": "personne", "head": "tête nue"}
ETAPES = {"pre": "Prétraitement", "inference": "Inférence", "post": "NMS",
          "conformite": "Conformité", "dessin": "Dessin"}
ETAPE_COULEURS = ["#8A96A6", "#0F4C9A", "#4F86C6", "#1E7F4F", "#F7B500"]
TEST_DIRS = ["data/processed/v2/images/test", "data/processed/v1/images/test"]

# Pictogrammes d'obligation (cercle bleu, dessin blanc), dans l'esprit des panneaux de chantier
SIGN_CASQUE = ('<svg viewBox="0 0 100 100" role="img" aria-label="Port du casque obligatoire">'
               '<circle cx="50" cy="50" r="48" fill="#0F4C9A"/>'
               '<path d="M27 56C27 39 37 27 50 27S73 39 73 56Z" fill="#fff"/>'
               '<path d="M45 31V56M55 31V56" stroke="#0F4C9A" stroke-width="3"/>'
               '<rect x="20" y="55" width="60" height="7" rx="3.5" fill="#fff"/>'
               '<path d="M33 66C33 79 41 87 50 87S67 79 67 66Z" fill="#fff"/></svg>')
SIGN_GILET = ('<svg viewBox="0 0 100 100" role="img" aria-label="Port du gilet obligatoire">'
              '<circle cx="50" cy="50" r="48" fill="#0F4C9A"/>'
              '<path d="M37 18H45L50 40L55 18H63L64 30Q66 42 75 45V82H25V45Q34 42 36 30Z" fill="#fff"/>'
              '<path d="M25 60H75M25 71H75" stroke="#0F4C9A" stroke-width="5"/></svg>')

CSS = """
<style>
:root{--ink:#14202E;--muted:#5B6878;--line:#D5DAE1;--paper:#FFFFFF;--blue:#0F4C9A;--yellow:#F7B500;
--ok:#1E7F4F;--ko:#C8102E;--na:#6B7785;--ok-bg:#E4F2EA;--ko-bg:#FBE6E9;--na-bg:#E8EBEF;
--cond:"Barlow Condensed","Barlow","Arial Narrow",sans-serif}
header[data-testid="stHeader"]{background:transparent}
.block-container{padding-top:2.6rem;max-width:1320px}

/* panneau d'en-tête : l'affiche de chantier */
.ev-sign{position:relative;display:grid;grid-template-columns:auto minmax(0,1fr) auto;gap:28px;align-items:center;
background:var(--paper);border:3px solid var(--ink);border-radius:10px;padding:22px 28px 40px;margin:0 0 18px}
.ev-sign::after{content:"";position:absolute;left:0;right:0;bottom:0;height:14px;border-radius:0 0 7px 7px;
background:repeating-linear-gradient(-45deg,var(--yellow) 0 16px,var(--ink) 16px 32px)}
.ev-signs{display:flex;gap:12px}
.ev-signs svg{width:88px;height:88px;display:block}
.ev-title{font-family:var(--cond);font-weight:700;font-size:clamp(1.9rem,3.2vw,2.9rem);line-height:1.02;
color:var(--ink);max-width:19ch}
.ev-sign p.ev-lead{color:var(--muted);font-size:1.02rem;line-height:1.45;margin:12px 0 0;max-width:60ch}
.ev-facts{margin:0;display:grid;gap:10px;border-left:1px solid var(--line);padding-left:24px;min-width:230px}
.ev-facts dt{color:var(--muted);font-size:.8rem;margin:0}
.ev-facts dd{margin:0;font-weight:600;color:var(--ink);font-size:.95rem}
@media (max-width:900px){.ev-sign{grid-template-columns:1fr;gap:16px;padding:18px 18px 36px}
.ev-signs svg{width:64px;height:64px}
.ev-facts{border-left:0;padding-left:0;border-top:1px solid var(--line);padding-top:14px}}

/* bandeau de verdict d'une analyse */
.ev-verdict{display:flex;justify-content:space-between;align-items:center;gap:16px;border-radius:6px;
padding:14px 18px;margin:0 0 14px}
.ev-verdict.ok{background:var(--ok);color:#fff}.ev-verdict.ko{background:var(--ko);color:#fff}
.ev-verdict.na{background:var(--na-bg);color:var(--ink)}
.ev-verdict-title{font-family:var(--cond);font-weight:700;font-size:1.65rem;line-height:1.1}
.ev-verdict-file{font-size:.85rem;opacity:.85;overflow-wrap:anywhere;margin-top:2px}
.ev-rate{text-align:right;white-space:nowrap}
.ev-rate b{display:block;font-family:var(--cond);font-weight:700;font-size:2.7rem;line-height:1}
.ev-rate span{font-size:.8rem;opacity:.85}

/* compteurs en ligne */
.ev-counts{display:flex;flex-wrap:wrap;row-gap:8px;margin:0 0 4px}
.ev-counts>div{padding-right:22px;margin-right:22px;border-right:1px solid var(--line)}
.ev-counts>div:last-child{border-right:0;margin-right:0}
.ev-counts b{display:block;font-family:var(--cond);font-weight:700;font-size:1.9rem;line-height:1.05;color:var(--ink)}
.ev-counts span{font-size:.82rem;color:var(--muted)}
.ev-counts .ok b{color:var(--ok)}.ev-counts .ko b{color:var(--ko)}.ev-counts .na b{color:var(--na)}
.ev-note{font-size:.85rem;color:var(--muted);margin:2px 0 14px}

/* liste des travailleurs */
.ev-list-title{font-weight:600;color:var(--ink);margin:0 0 6px}
.ev-workers{max-height:470px;overflow-y:auto;padding-right:4px;margin-bottom:16px}
.ev-w{display:flex;gap:12px;align-items:flex-start;padding:10px 4px 10px 12px;border-left:4px solid var(--na);
border-bottom:1px solid var(--line)}
.ev-w.ok{border-left-color:var(--ok)}.ev-w.ko{border-left-color:var(--ko)}
.ev-w img,.ev-w .ev-noimg{width:52px;height:68px;object-fit:cover;border-radius:4px;background:var(--na-bg);flex:none}
.ev-w-body{min-width:0;flex:1}
.ev-w-head{display:flex;justify-content:space-between;align-items:baseline;gap:8px}
.ev-w-head b{color:var(--ink)}
.ev-st{font-size:.78rem;font-weight:600;padding:1px 8px;border-radius:4px;white-space:nowrap}
.ev-st.ok{background:var(--ok-bg);color:var(--ok)}.ev-st.ko{background:var(--ko-bg);color:var(--ko)}
.ev-st.na{background:var(--na-bg);color:var(--na)}
.ev-why{color:var(--ink);font-size:.9rem;margin:2px 0 6px}
.ev-eq{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.ev-eq span{font-size:.78rem;font-weight:600;padding:1px 8px;border-radius:4px}
.ev-eq .on{background:var(--ok-bg);color:var(--ok)}.ev-eq .off{background:var(--ko-bg);color:var(--ko)}
.ev-eq .est{color:var(--muted);font-weight:500;padding:0}

/* temps de traitement */
.ev-time{font-size:.88rem;color:var(--ink)}
.ev-bar{display:flex;height:8px;border-radius:4px;overflow:hidden;background:var(--na-bg);margin:6px 0}
.ev-bar div{height:100%}
.ev-legend{display:flex;flex-wrap:wrap;gap:2px 14px;font-size:.78rem;color:var(--muted)}
.ev-legend i{display:inline-block;width:8px;height:8px;border-radius:2px;margin-right:5px}

/* état vide */
.ev-empty{border:2px dashed #C3CAD3;border-radius:8px;padding:26px 28px;margin-bottom:16px;background:var(--paper);color:var(--muted)}
.ev-empty b{display:block;color:var(--ink);font-size:1.05rem;margin-bottom:4px}

/* méthode : les 4 étapes du pipeline */
.ev-steps{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));margin:8px 0 26px;counter-reset:etape}
.ev-step{position:relative;padding-right:18px}
.ev-step::before{counter-increment:etape;content:counter(etape);position:relative;z-index:1;display:flex;
align-items:center;justify-content:center;width:34px;height:34px;border-radius:50%;background:var(--blue);
color:#fff;font-family:var(--cond);font-weight:700;font-size:1.15rem}
.ev-step::after{content:"";position:absolute;top:16px;left:34px;right:0;height:2px;background:var(--line)}
.ev-step:last-child::after{display:none}
.ev-step b{display:block;margin:10px 0 4px;color:var(--ink)}
.ev-step span{font-size:.88rem;color:var(--muted);line-height:1.4}
@media (max-width:760px){.ev-steps{grid-template-columns:1fr 1fr;row-gap:18px}.ev-step::after{display:none}}
.ev-zones svg{width:100%;max-width:300px;display:block}

/* barre latérale (fond sombre, voir config.toml) */
.ev-brand{display:flex;align-items:center;gap:12px;margin:0 0 6px}
.ev-brand svg{width:42px;height:42px;flex:none}
.ev-brand b{display:block;font-family:var(--cond);font-weight:700;font-size:1.6rem;line-height:1;color:#fff}
.ev-brand span{display:block;font-size:.8rem;line-height:1.3;color:#9AA7B8;margin-top:4px}
.ev-keys div{display:flex;align-items:center;gap:9px;margin:6px 0;font-size:.88rem}
.ev-keys i{display:inline-block;width:16px;height:11px;border:2px solid;border-radius:2px;flex:none}
.ev-foot{font-size:.78rem;color:#9AA7B8;margin-top:22px;line-height:1.4}
</style>
"""


# ---------------------------------------------------------------- outils
def esc(text):
    return html.escape(str(text))


def raison(w):
    return RAISONS.get(w.reason, w.reason.replace("tete", "tête"))


def pluriel(n, mot):
    return f"{n} {mot}{'s' if n > 1 else ''}"


@st.cache_resource
def load_detector(path):
    return OnnxDetector(path)        # chargé une seule fois, puis gardé en mémoire


def analyse(img, detector, model_name):
    """Détection + conformité + dessin. Résultat gardé en mémoire : changer d'affichage ne relance rien."""
    key = (hashlib.md5(img.tobytes()).hexdigest(), model_name, round(detector.conf, 2), round(detector.iou, 2))
    cache = st.session_state.setdefault("analyses", {})
    if key not in cache:
        dets, times = detector(img)
        workers, summary = evaluate(dets, img.shape, need_vest=uses_vest(detector))
        cache[key] = (draw(img, dets, workers, summary), workers, summary, times)
        while len(cache) > 24:
            cache.pop(next(iter(cache)))
    return key, cache[key]


def test_images():
    for folder in TEST_DIRS:
        files = sorted(p for p in Path(folder).glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        if files:
            return files
    return []


def vignette(img, box):
    """Petite image du travailleur, intégrée en base64 dans la liste."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return ""
    crop = img[y1:y2, x1:x2]
    scale = 136 / max(crop.shape[:2])
    if scale < 1:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode() if ok else ""


# ---------------------------------------------------------------- morceaux d'interface (HTML)
def html_block(text):
    st.markdown(text, unsafe_allow_html=True)


def empty_state(title, text):
    html_block(f'<div class="ev-empty"><b>{esc(title)}</b>{esc(text)}</div>')


def header(model_name, names, need_vest):
    signs = SIGN_CASQUE + (SIGN_GILET if need_vest else "")
    titre = "Port du casque et du gilet obligatoire" if need_vest else "Port du casque obligatoire"
    classes = ", ".join(NOMS.get(n, n) for n in names)
    html_block(
        f'<section class="ev-sign"><div class="ev-signs">{signs}</div>'
        f'<div><div class="ev-title">{titre}</div>'
        '<p class="ev-lead">EPI Vision repère chaque travailleur sur une photo, une vidéo ou la webcam, '
        "et signale l'équipement qui manque.</p></div>"
        '<dl class="ev-facts">'
        f'<div><dt>Modèle</dt><dd>{esc(model_name)}</dd></div>'
        f'<div><dt>Détecte</dt><dd>{esc(classes)}</dd></div>'
        '<div><dt>Exécution</dt><dd>CPU avec ONNX Runtime, images 416 px</dd></div>'
        "</dl></section>")


def verdict_band(summary, filename):
    n, nc, ind = summary["travailleurs"], summary["NON_CONFORME"], summary["INDETERMINE"]
    if n == 0:
        tone, title = "na", "Aucun travailleur détecté"
    elif nc:
        tone, title = "ko", f"{pluriel(nc, 'travailleur')} sans équipement complet"
    elif ind:
        tone, title = "na", f"Aucun équipement manquant, {pluriel(ind, 'cas')} indéterminé{'s' if ind > 1 else ''}"
    else:
        tone, title = "ok", "Tous les travailleurs sont équipés"
    taux = summary["taux_conformite"]
    rate = "–" if taux is None else f"{taux:.0%}".replace("%", " %")
    return (f'<div class="ev-verdict {tone}"><div><div class="ev-verdict-title">{title}</div>'
            f'<div class="ev-verdict-file">{esc(filename)}</div></div>'
            f'<div class="ev-rate"><b>{rate}</b><span>taux de conformité</span></div></div>')


def counts(items):
    """items : liste de (valeur, libellé, ton)."""
    return '<div class="ev-counts">' + "".join(
        f'<div class="{tone}"><b>{esc(value)}</b><span>{esc(label)}</span></div>'
        for value, label, tone in items) + "</div>"


def workers_list(img, workers, need_vest):
    rows = []
    for i, w in enumerate(workers, 1):
        tone = TON[w.status]
        src = vignette(img, w.box)
        pic = f'<img src="{src}" alt="Travailleur {i}">' if src else '<div class="ev-noimg"></div>'
        eq = f'<span class="{"on" if w.helmet else "off"}">{"✓" if w.helmet else "✗"} Casque</span>'
        if need_vest:
            eq += f'<span class="{"on" if w.vest else "off"}">{"✓" if w.vest else "✗"} Gilet</span>'
        elif w.bare_head:
            eq += '<span class="off">Tête nue</span>'
        if w.virtual:
            eq += ('<span class="est" title="Personne non détectée : position déduite du casque, '
                   'de la tête ou du gilet">position estimée</span>')
        rows.append(f'<div class="ev-w {tone}">{pic}<div class="ev-w-body">'
                    f'<div class="ev-w-head"><b>Travailleur {i}</b>'
                    f'<span class="ev-st {tone}">{STATUT[w.status]}</span></div>'
                    f'<div class="ev-why">{esc(raison(w))}</div><div class="ev-eq">{eq}</div></div></div>')
    return '<div class="ev-workers">' + "".join(rows) + "</div>"


def timing(times):
    total = sum(times.values()) or 1.0
    bar = "".join(f'<div style="width:{100 * v / total:.1f}%;background:{ETAPE_COULEURS[i % 5]}"></div>'
                  for i, v in enumerate(times.values()))
    leg = "".join(f'<span><i style="background:{ETAPE_COULEURS[i % 5]}"></i>{ETAPES.get(k, k)} {v:.1f} ms</span>'
                  for i, (k, v) in enumerate(times.items()))
    return (f'<div class="ev-time">Analyse en <b>{total:.0f} ms</b>, soit {1000 / total:.0f} images par seconde '
            f'sur CPU</div><div class="ev-bar">{bar}</div><div class="ev-legend">{leg}</div>')


# ---------------------------------------------------------------- photo et webcam
def show(idx, name, img, detector, model_name, source):
    key, (annotated, workers, summary, times) = analyse(img, detector, model_name)
    need_vest = "sans_gilet" in summary
    tag = f"{idx}-{key[0][:10]}"

    bilan = st.session_state.setdefault("bilan", {})
    if key not in bilan:                                 # une ligne par analyse dans le bilan de la séance
        bilan[key] = {"Heure": datetime.now().strftime("%H:%M:%S"), "Source": source, "Fichier": name,
                      "Modèle": model_name, "Travailleurs": summary["travailleurs"],
                      "Conformes": summary["CONFORME"], "Non conformes": summary["NON_CONFORME"],
                      "Indéterminés": summary["INDETERMINE"], "Taux": summary["taux_conformite"]}

    with st.container(border=True):
        html_block(verdict_band(summary, name))
        html_block(counts([(summary["travailleurs"], "travailleurs", ""),
                           (summary["CONFORME"], "conformes", "ok"),
                           (summary["NON_CONFORME"], "non conformes", "ko"),
                           (summary["INDETERMINE"], "indéterminés", "na")]))
        if need_vest and summary["NON_CONFORME"]:
            html_block(f'<div class="ev-note">Parmi les non conformes : {summary["sans_casque"]} sans casque, '
                       f'{summary["sans_gilet"]} sans gilet.</div>')
        else:
            html_block('<div class="ev-note"></div>')

        left, right = st.columns([3, 2], gap="large")
        with left:
            vue = st.segmented_control("Affichage", ["Annotée", "Originale"], default="Annotée",
                                       key=f"vue-{tag}", label_visibility="collapsed")
            shown = img if vue == "Originale" else annotated
            st.image(cv2.cvtColor(shown, cv2.COLOR_BGR2RGB), width="stretch")
        with right:
            if workers:
                html_block('<div class="ev-list-title">Travailleurs</div>')
                html_block(workers_list(img, workers, need_vest))
            else:
                empty_state("Personne sur cette image",
                            "Baissez le seuil de confiance dans la barre latérale, ou essayez une photo plus nette.")
            html_block(timing(times))

        if workers:
            with st.expander("Tableau détaillé"):
                rows = []
                for i, w in enumerate(workers, 1):
                    row = {"Travailleur": i, "Statut": STATUT[w.status], "Raison": raison(w),
                           "Casque": "oui" if w.helmet else "non"}
                    if need_vest:
                        row["Gilet"] = "oui" if w.vest else "non"
                    else:
                        row["Tête nue"] = "oui" if w.bare_head else "non"
                    row["Position estimée"] = "oui" if w.virtual else "non"
                    row["Confiance"] = round(float(w.score), 2)
                    rows.append(row)
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                             column_config={"Confiance": st.column_config.ProgressColumn(
                                 "Confiance", min_value=0.0, max_value=1.0, format="%.2f")})

        payload = {"image": name, "modele": model_name, "resume": summary,
                   "travailleurs": [{"box": [round(v) for v in w.box], "statut": w.status,
                                     "raison": w.reason, "casque": w.helmet > 0, "tete_nue": w.bare_head > 0,
                                     "gilet": w.vest > 0, "position_estimee": bool(w.virtual)} for w in workers]}
        png = cv2.imencode(".png", annotated)[1].tobytes()
        b1, b2, _ = st.columns([1, 1, 2])
        b1.download_button("Image annotée", png, file_name=f"{Path(name).stem}_annotee.png", mime="image/png",
                           key=f"png-{tag}", icon=":material/download:", width="stretch")
        b2.download_button("Rapport JSON", json.dumps(payload, ensure_ascii=False, indent=2),
                           file_name=f"{Path(name).stem}.json", mime="application/json",
                           key=f"json-{tag}", icon=":material/download:", width="stretch")


def photo_section(detector, model_name):
    files = st.file_uploader("Photos du chantier (JPG ou PNG, plusieurs à la fois si besoin)",
                             type=["jpg", "jpeg", "png"], accept_multiple_files=True)
    samples = test_images()
    if samples and st.button("Essayer avec une photo du jeu de test", icon=":material/shuffle:",
                             help=f"Tire au hasard une des {len(samples)} photos de test"):
        st.session_state["sample"] = str(random.choice(samples))
    items = [(f.name, cv2.imdecode(np.frombuffer(f.getvalue(), np.uint8), cv2.IMREAD_COLOR)) for f in files or []]
    if not items and st.session_state.get("sample"):
        path = Path(st.session_state["sample"])
        items = [(path.name, cv2.imread(str(path)))]
    if not items:
        empty_state("Déposez une photo pour commencer",
                    "Chaque travailleur reçoit un cadre vert s'il est équipé, rouge s'il lui manque un équipement, "
                    "gris si on ne peut pas juger. La liste à droite de l'image donne la raison.")
        return
    for idx, (name, img) in enumerate(items):
        if img is None:
            st.error(f"{name} n'est pas une image lisible. Déposez un fichier JPG ou PNG.")
        else:
            show(idx, name, img, detector, model_name, "Photo")


# ---------------------------------------------------------------- webcam : photo ou vidéo en direct
def webcam_section(detector, model_name):
    mode = st.segmented_control("Mode", ["Vidéo en direct", "Photo"], default="Vidéo en direct",
                                key="cam-mode", label_visibility="collapsed")
    if mode == "Photo":
        webcam_photo(detector, model_name)
    else:
        webcam_live(detector)


def webcam_photo(detector, model_name):
    shot = st.camera_input("Prenez une photo : le contrôle s'affiche juste en dessous")
    if shot is None:
        return
    img = cv2.imdecode(np.frombuffer(shot.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    show(0, f"webcam_{datetime.now():%H%M%S}.jpg", img, detector, model_name, "Webcam")


def open_camera(index):
    """Ouvre la webcam de l'ordinateur qui exécute Streamlit (DirectShow sous Windows : ouverture rapide)."""
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(index)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(index)                    # second essai avec le pilote par défaut
    return cap if cap.isOpened() else None


def start_writer(path, frames, fps):
    """Crée le MP4 avec la cadence réellement obtenue, puis écrit les images déjà analysées."""
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    writer = Mp4Writer(path, min(max(fps, 5.0), 30.0), w, h)
    for f in frames:
        writer.write(f)
    return writer


def last_recording():
    path = st.session_state.get("live_last")
    if not path or not Path(path).exists() or Path(path).stat().st_size == 0:
        return
    with st.container(border=True):
        html_block('<div class="ev-list-title">Dernier enregistrement du direct</div>')
        left, right = st.columns([3, 2], gap="large")
        left.video(path)
        right.caption(f"Vidéo annotée enregistrée dans {path}")
        right.download_button("Télécharger l'enregistrement", Path(path).read_bytes(), file_name=Path(path).name,
                              mime="video/mp4", key="dl-live", icon=":material/download:", width="stretch")


def webcam_live(detector):
    c1, c2, c3 = st.columns(3, gap="large", vertical_alignment="bottom")
    cam = c1.selectbox("Caméra", [0, 1, 2], key="live_cam",
                       format_func=lambda i: "Webcam intégrée (0)" if i == 0 else f"Caméra externe ({i})")
    record = c2.toggle("Enregistrer la vidéo annotée", key="live_rec",
                       help="Le fichier MP4 est gardé dans reports/videos, utile pour la soutenance.")
    on = c3.toggle("Démarrer le direct", key="live_on")
    if not on:
        empty_state("Activez « Démarrer le direct »",
                    "La webcam de cet ordinateur est analysée en continu, avec le modèle et les seuils de la "
                    "barre latérale. Désactivez l'interrupteur pour arrêter et libérer la caméra.")
        last_recording()
        return
    cap = open_camera(cam)
    if cap is None:
        st.error(f"La caméra {cam} ne s'ouvre pas. Fermez les applications qui l'utilisent (Teams, Zoom, "
                 "Caméra Windows), puis réessayez ou choisissez une autre caméra.")
        return

    with st.container(border=True):
        band, nums = st.empty(), st.empty()
        left, right = st.columns([3, 2], gap="large")
        frame_ph, session_ph = left.empty(), left.empty()
        with right:
            html_block("<div class=\"ev-list-title\">Travailleurs à l'image</div>")
            list_ph = st.empty()

    path = Path("reports/videos") / f"webcam_{datetime.now():%Y%m%d_%H%M%S}.mp4" if record else None
    if path:
        st.session_state["live_last"] = str(path)        # affiché sous le direct une fois celui-ci arrêté
    writer, buffer = None, []
    n = n_ko = 0
    t0 = last = time.perf_counter()
    try:
        while True:                       # s'arrête quand l'interrupteur change : Streamlit relance le script
            ok, frame = cap.read()
            if not ok:
                st.warning("La caméra ne renvoie plus d'image. Désactivez puis réactivez le direct.")
                break
            annotated, workers, summary, _ = analyse_frame(detector, frame)
            n += 1
            n_ko += summary["NON_CONFORME"] > 0
            frame_ph.image(annotated, channels="BGR", width="stretch", output_format="JPEG")
            if path:
                if writer is None:
                    buffer.append(annotated)
                    if len(buffer) == 15:        # cadence réelle mesurée sur les 15 premières images
                        writer = start_writer(path, buffer, n / (time.perf_counter() - t0))
                        buffer = []
                else:
                    writer.write(annotated)
            now = time.perf_counter()
            if n == 1 or now - last >= 0.5:      # textes rafraîchis deux fois par seconde : ils restent lisibles
                last = now
                band.markdown(verdict_band(summary, f"Caméra {cam}, en direct"), unsafe_allow_html=True)
                nums.markdown(counts([(summary["travailleurs"], "travailleurs", ""),
                                      (summary["CONFORME"], "conformes", "ok"),
                                      (summary["NON_CONFORME"], "non conformes", "ko"),
                                      (summary["INDETERMINE"], "indéterminés", "na")])
                              + '<div class="ev-note"></div>', unsafe_allow_html=True)
                list_ph.markdown(workers_list(frame, workers, "sans_gilet" in summary) if workers else
                                 '<div class="ev-why">Personne à l\'image pour le moment.</div>',
                                 unsafe_allow_html=True)
                session_ph.markdown(
                    '<div class="ev-note"></div>'
                    + counts([(n, "images analysées", ""),
                              (f"{n_ko / n:.0%}".replace("%", " %"), "images avec un manquement",
                               "ko" if n_ko else "ok"),
                              (f"{n / (now - t0):.0f}", "images par seconde", "")])
                    + (f'<div class="ev-note">Enregistrement en cours dans {path}</div>' if path else ""),
                    unsafe_allow_html=True)
    finally:                              # caméra libérée et vidéo finalisée, même si le script est interrompu
        cap.release()
        if path and writer is None and buffer:
            writer = start_writer(path, buffer, n / max(time.perf_counter() - t0, 1e-3))
        if writer is not None:
            writer.close()


# ---------------------------------------------------------------- vidéo
def run_video(vid, detector, stride):
    """Analyse la vidéo déposée et renvoie tout ce qu'il faut pour l'afficher."""
    bar = st.progress(0.0, text="Analyse de la vidéo…")

    def progress(i, total):
        if total and (i % 5 == 0 or i >= total):
            bar.progress(min(i / total, 1.0), text=f"Image {i} sur {total}")

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        src = Path(tmp) / f"source{Path(vid.name).suffix.lower()}"
        src.write_bytes(vid.getvalue())                 # OpenCV lit un fichier, pas des octets
        out = Path(tmp) / "annote.mp4"
        rows, _ = process_video(detector, src, out, stride=stride, progress=progress)
        video_bytes = out.read_bytes() if rows else b""
    bar.empty()
    saved = Path("reports/videos") / f"{Path(vid.name).stem}_annote.mp4"
    if rows:                                            # copie gardée pour le rapport / la soutenance
        saved.parent.mkdir(parents=True, exist_ok=True)
        saved.write_bytes(video_bytes)
    return {"name": vid.name, "rows": rows, "resume": summarize(rows), "video": video_bytes,
            "saved": str(saved), "duree_s": time.perf_counter() - t0}


def show_video_result(res):
    rows, r = res["rows"], res["resume"]
    if not rows:
        st.warning("Aucune image n'a pu être lue dans cette vidéo. Essayez un fichier MP4 (codec H.264).")
        return
    part = r["part_images_non_conformes"]
    tone = "ko" if part else "ok"
    title = (f"Non-conformité sur {part:.0%} des images analysées".replace("%", " %") if part
             else "Aucune non-conformité sur la vidéo")
    with st.container(border=True):
        html_block(f'<div class="ev-verdict {tone}"><div><div class="ev-verdict-title">{title}</div>'
                   f'<div class="ev-verdict-file">{esc(res["name"])}</div></div>'
                   f'<div class="ev-rate"><b>{1 - part:.0%}</b><span>images sans manquement</span></div></div>'
                   .replace("%</b>", " %</b>"))
        html_block(counts([(r["images_analysees"], "images analysées", ""),
                           (r["images_avec_non_conforme"], "images avec un manquement", "ko" if part else "ok"),
                           (r["max_travailleurs"], "travailleurs au maximum", ""),
                           (f"{r['latence_mediane_ms']:.0f} ms", "par image (médiane)", "")]))
        html_block('<div class="ev-note"></div>')
        left, right = st.columns([3, 2], gap="large")
        left.video(res["video"], format="video/mp4")
        with right:
            html_block('<div class="ev-list-title">Travailleurs au fil de la vidéo</div>')
            df = pd.DataFrame(rows).rename(columns={"temps_s": "Temps (s)", "conformes": "Conformes",
                                                    "non_conformes": "Non conformes"})
            st.line_chart(df, x="Temps (s)", y=["Conformes", "Non conformes"],
                          color=["#1E7F4F", "#C8102E"], y_label="Travailleurs", height=240)
            st.caption(f"{r['fps_traitement']:.0f} images par seconde sur CPU, analyse terminée en "
                       f"{res['duree_s']:.0f} s. Copie de la vidéo annotée : {res['saved']}")
            stem = Path(res["name"]).stem
            d1, d2 = st.columns(2)
            d1.download_button("Vidéo annotée", res["video"], file_name=f"{stem}_annote.mp4",
                               mime="video/mp4", key="dl-video", icon=":material/download:", width="stretch")
            d2.download_button("Détail CSV", pd.DataFrame(rows).to_csv(index=False),
                               file_name=f"{stem}_images.csv", mime="text/csv", key="dl-csv",
                               icon=":material/download:", width="stretch")


def video_section(detector, settings):
    c1, c2 = st.columns([3, 1], gap="large")
    vid = c1.file_uploader("Vidéo du chantier (MP4, AVI, MOV ou MKV)", type=["mp4", "avi", "mov", "mkv"])
    stride = c2.select_slider("Analyser 1 image sur", options=[1, 2, 3, 5, 10], value=2,
                              help="2 analyse une image sur deux : deux fois plus rapide, "
                                   "la vidéo annotée garde la même durée.")
    if vid is None:
        empty_state("Déposez une vidéo pour commencer",
                    "Elle est analysée image par image avec le même modèle et la même règle. Vous récupérez la "
                    "vidéo annotée et la courbe des travailleurs conformes et non conformes au fil du temps.")
        return
    key = (vid.name, vid.size, stride, *settings)       # nouvelle analyse si un réglage change
    result = st.session_state.get("video")
    if result is None or result["key"] != key:
        if not st.button("Analyser la vidéo", type="primary", icon=":material/play_arrow:"):
            return
        try:
            result = run_video(vid, detector, stride)
        except ValueError as err:
            st.error(str(err))
            return
        result["key"] = key
        st.session_state["video"] = result               # gardé quand on clique sur un téléchargement
    show_video_result(result)


# ---------------------------------------------------------------- bilan de la séance
def bilan_section():
    bilan = st.session_state.get("bilan", {})
    if not bilan:
        empty_state("Le bilan est vide",
                    "Chaque photo analysée (onglet Photo, ou Webcam en mode photo) s'ajoute ici. Vous obtenez un tableau "
                    "récapitulatif à télécharger pour le compte rendu.")
        return
    df = pd.DataFrame(list(bilan.values()))
    judged = int(df["Conformes"].sum() + df["Non conformes"].sum())
    taux = df["Conformes"].sum() / judged if judged else None
    with st.container(border=True):
        html_block(counts([(len(df), "photos analysées", ""),
                           (int(df["Travailleurs"].sum()), "travailleurs contrôlés", ""),
                           (int(df["Non conformes"].sum()), "non conformes", "ko"),
                           ("–" if taux is None else f"{taux:.0%}".replace("%", " %"), "taux de conformité global",
                            "ok" if taux and taux >= 0.8 else "ko" if taux is not None else "na")]))
        html_block('<div class="ev-note"></div>')
        st.dataframe(df, hide_index=True, width="stretch",
                     column_config={"Taux": st.column_config.ProgressColumn(
                         "Taux", min_value=0.0, max_value=1.0, format="percent")})
        if len(df) > 1:
            chart = df.assign(Photo=[f"{i + 1}. {f}" for i, f in enumerate(df["Fichier"])])
            st.bar_chart(chart, x="Photo", y=["Conformes", "Non conformes", "Indéterminés"],
                         color=["#1E7F4F", "#C8102E", "#8A96A6"], y_label="Travailleurs", height=260)
        b1, b2, _ = st.columns([1, 1, 2])
        b1.download_button("Bilan CSV", df.to_csv(index=False), file_name="bilan_epi.csv", mime="text/csv",
                           icon=":material/download:", width="stretch")
        if b2.button("Vider le bilan", icon=":material/delete:", width="stretch"):
            st.session_state["bilan"] = {}
            st.rerun()


# ---------------------------------------------------------------- méthode
ZONES_SVG = """<div class="ev-zones"><svg viewBox="0 0 300 290" role="img" aria-label="Zones tête et torse">
<rect x="70" y="20" width="110" height="250" rx="4" fill="none" stroke="#14202E" stroke-width="2" stroke-dasharray="6 5"/>
<rect x="70" y="0" width="110" height="95" fill="#0F4C9A" opacity=".18"/>
<rect x="70" y="70" width="110" height="125" fill="#F7B500" opacity=".28"/>
<line x1="70" y1="20" x2="180" y2="20" stroke="#14202E" stroke-width="2"/>
<text x="190" y="40" font-size="14" fill="#0F4C9A" font-weight="700">Zone tête</text>
<text x="190" y="58" font-size="12" fill="#5B6878">de −10 % à 30 %</text>
<text x="190" y="138" font-size="14" fill="#8A5A00" font-weight="700">Zone torse</text>
<text x="190" y="156" font-size="12" fill="#5B6878">de 20 % à 70 %</text>
<text x="8" y="24" font-size="12" fill="#5B6878">haut</text>
<text x="8" y="274" font-size="12" fill="#5B6878">bas</text>
<text x="125" y="250" font-size="12" fill="#5B6878" text-anchor="middle">personne</text>
</svg></div>"""


def methode_section(model_path, need_vest):
    html_block('<div class="ev-steps">'
               '<div class="ev-step"><b>Prétraitement</b><span>L\'image est mise en 416 × 416 sans '
               'déformation (letterbox), en RGB, pixels divisés par 255.</span></div>'
               '<div class="ev-step"><b>Détection YOLOv8n</b><span>Le backbone pré-entraîné sur COCO produit '
               '3 549 propositions de boîtes.</span></div>'
               '<div class="ev-step"><b>Tri des boîtes</b><span>Seuil de confiance, puis NMS classe par classe '
               'pour supprimer les doublons.</span></div>'
               '<div class="ev-step"><b>Conformité</b><span>Chaque équipement est rattaché à une personne, '
               'qui reçoit un statut et une raison.</span></div></div>')
    c1, c2 = st.columns([1, 2], gap="large")
    with c1:
        html_block(ZONES_SVG)
    with c2:
        st.markdown("#### La règle de conformité")
        st.markdown(
            "- Un casque appartient à une personne si son centre tombe dans la **zone tête** "
            "et si au moins la moitié de sa surface est dans le cadre de la personne.\n"
            + ("- Un gilet suit la même règle avec la **zone torse**.\n" if need_vest else "")
            + "- **Conforme** : " + ("casque et gilet présents." if need_vest else "casque présent.")
            + "\n- **Non conforme** : au moins un équipement manque.\n"
            + "- **Indéterminé** : " + ("la tête ou le torse sort de l'image." if need_vest
                                        else "la tête sort de l'image.")
            + "\n- Un équipement vu sans personne détectée crée un travailleur à **position estimée**. "
            "Un objet tenu à la main n'est pas compté comme porté.")
    table = Path("reports/results/tableau.csv")
    if table.exists():
        st.markdown("#### Résultats sur le jeu de test")
        st.dataframe(pd.read_csv(table), hide_index=True, width="stretch")
    bench = Path("reports/results") / f"benchmark_{model_path.stem}.json"
    if bench.exists():
        b = json.loads(bench.read_text(encoding="utf-8"))
        lat = b.get("latence_ms", {}).get("total", {})
        st.markdown(f"#### Vitesse sur CPU de {model_path.name}")
        html_block(counts([(f"{lat.get('mediane', 0):.1f} ms", "par image (médiane)", ""),
                           (f"{lat.get('p95', 0):.1f} ms", "95e centile", ""),
                           (f"{b.get('fps', 0):.0f}", "images par seconde", "ok")]))


# ---------------------------------------------------------------- page
def sidebar(models, default):
    with st.sidebar:
        html_block(f'<div class="ev-brand">{SIGN_CASQUE}<div><b>EPI Vision</b>'
                   '<span>Contrôle des équipements de protection</span></div></div>')
        model_path = st.selectbox("Modèle", models, index=default, format_func=lambda p: p.name)
        conf = st.slider("Seuil de confiance", 0.05, 0.95, 0.35, 0.05,
                         help="Plus haut : moins de fausses détections, mais plus d'oublis.")
        iou = st.slider("Seuil IoU de la NMS", 0.10, 0.90, 0.45, 0.05,
                        help="Recouvrement à partir duquel deux boîtes sont considérées comme un doublon.")
    return model_path, conf, iou


def sidebar_legend(need_vest):
    with st.sidebar:
        st.divider()
        st.markdown("**Couleurs des cadres**")
        html_block('<div class="ev-keys">'
                   '<div><i style="border-color:#3CB44B"></i>Travailleur conforme</div>'
                   '<div><i style="border-color:#DC2828"></i>Travailleur non conforme</div>'
                   '<div><i style="border-color:#A0A0A0"></i>Travailleur indéterminé</div>'
                   '<div><i style="border-color:#00FFFF"></i>Casque</div>'
                   + ('<div><i style="border-color:#FF8C00"></i>Gilet</div>' if need_vest else
                      '<div><i style="border-color:#FF0000"></i>Tête nue</div>')
                   + "</div>")
        if not need_vest:
            st.info("Ce modèle ne détecte pas les gilets : seul le casque est contrôlé. "
                    "Choisissez le modèle E5 pour la règle casque + gilet.")
        html_block('<div class="ev-foot">Sujet 17, détection des EPI. YOLOv8n exporté en ONNX, '
                   'exécuté sur CPU.</div>')


def main():
    st.set_page_config(page_title="EPI Vision · contrôle des EPI", page_icon="🦺", layout="wide")
    html_block(CSS)
    models = sorted(Path("models").glob("*.onnx"))
    if not models:
        st.error("Aucun modèle dans models/. Exportez d'abord un modèle en ONNX (étape 9), "
                 "puis relancez l'application.")
        st.stop()
    default = next((i for i, p in enumerate(models) if "css" in p.stem.lower() or "e5" in p.stem.lower()), 0)
    model_path, conf, iou = sidebar(models, default)

    detector = load_detector(str(model_path))
    detector.conf, detector.iou = conf, iou
    need_vest = uses_vest(detector)
    sidebar_legend(need_vest)

    header(model_path.name, list(detector.names.values()), need_vest)
    tabs = st.tabs([":material/image: Photo", ":material/movie: Vidéo", ":material/videocam: Webcam",
                    ":material/assignment: Bilan de la séance", ":material/schema: Méthode"])
    with tabs[0]:
        photo_section(detector, model_path.name)
    with tabs[1]:
        video_section(detector, (model_path.name, conf, iou))
    with tabs[3]:
        bilan_section()
    with tabs[4]:
        methode_section(model_path, need_vest)
    with tabs[2]:                 # en dernier : le direct tourne en boucle, les autres onglets sont déjà affichés
        webcam_section(detector, model_path.name)


if __name__ == "__main__":      # Streamlit exécute ce fichier comme __main__
    main()