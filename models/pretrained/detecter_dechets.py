"""
Détection adaptative et multi-zoom des déchets (CoastPulse).

NOTRE REPÈRE est 640x640 : le modèle reçoit TOUJOURS des images de 640 px
(il a été entraîné en 640). Pour mieux voir les petits objets, on lui envoie
des morceaux de l'image de plus en plus petits, qu'il agrandit à 640 :

  - Passe globale : l'image entière (agrandie à 640 si elle est plus petite)
                    -> trouve les GROS objets.
  - Zoom x2       : tuiles de 320 px agrandies à 640 -> objets MOYENS.
  - Zoom x3       : tuiles de 213 px agrandies à 640 -> PETITS objets.
  - Zoom x4       : tuiles de 160 px agrandies à 640 -> TRÈS PETITS fragments.
Dans les tuiles zoomées, les objets trop grands (> 25 % de la tuile) sont
ignorés : ce sont souvent des fausses détections (ex. la mer floue).

Le choix des zooms est automatique selon la taille de l'image :
  - image <= 1280 px  -> zooms 1, 2, 3 et 4 (petite image : il faut zoomer)
  - image  > 1280 px  -> zoom 1 seulement (tuiles 640 à pleine résolution,
                         ex. photo de drone : les détails sont déjà là)
Toutes les détections sont fusionnées : un objet vu plusieurs fois n'est
compté qu'une seule fois, avec sa détection la plus sûre.

Utilisation :
    python detecter_dechets.py                        -> analyse test2.jpg
    python detecter_dechets.py photo.jpg              -> zooms automatiques
    python detecter_dechets.py photo.jpg --zooms 1 2  -> zooms choisis à la main
    python detecter_dechets.py photo.jpg --conf 0.4   -> plus strict
"""

# ----------------------------------------------------------------------------
# 1. IMPORTS
# ----------------------------------------------------------------------------
import argparse  # pour lire les options passées dans le terminal (--conf, etc.)
import math  # pour les arrondis vers le haut / vers le bas
import time  # pour mesurer la durée de l'analyse
from collections import Counter  # pour compter les objets par catégorie
from pathlib import Path  # pour manipuler les chemins de fichiers proprement

import cv2  # OpenCV : lecture, redimensionnement et dessin sur les images
import numpy as np  # calcul sur les tableaux (masques, pixels)
from ultralytics import YOLO  # la librairie qui charge et exécute le modèle YOLO

# ----------------------------------------------------------------------------
# 2. PARAMÈTRES GÉNÉRAUX
# ----------------------------------------------------------------------------
DOSSIER = Path(__file__).resolve().parent  # dossier de ce script (là où sont best.pt et les images)
REPERE = 640  # NOTRE REPÈRE : taille d'entrée du modèle (entraîné en 640x640)
LIMITE_PETITE = 1280  # en dessous de cette taille, l'image est considérée "petite" -> on zoome
FACTEUR_MAX = 4.0  # on n'agrandit jamais l'image entière plus de 4 fois (sinon trop floue)
SEUIL_IOS = 0.8  # si un objet est à 80 % inclus dans un autre, c'est un doublon
PART_MAX_ZOOM = 0.25  # dans une tuile zoomée (x2 et plus), un objet > 25 % de la tuile est ignoré
                      # (souvent une fausse détection ou un gros objet coupé, déjà vu par la passe globale)

# Noms affichés : on corrige le nom tronqué "Cardboar" venant du modèle
NOMS_AFFICHES = {"Cardboar": "Cardboard"}  # les autres noms restent identiques

# Couleur de chaque catégorie (format BGR utilisé par OpenCV : Bleu, Vert, Rouge)
COULEURS = {
    "Cardboar": (80, 150, 220),  # carton : orange clair
    "Fabrics": (180, 80, 200),  # tissu : violet
    "Glass": (230, 200, 60),  # verre : cyan
    "Metal": (160, 160, 160),  # métal : gris
    "Other": (60, 60, 230),  # autre : rouge
    "Plastic": (240, 120, 30),  # plastique : bleu
    "Wood": (40, 110, 60),  # bois : vert foncé
}

# ----------------------------------------------------------------------------
# 3. OPTIONS DU TERMINAL
# ----------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Détection adaptative multi-zoom des déchets")  # lecteur d'options
parser.add_argument("image", nargs="?", default="test1.jpg", help="image à analyser")  # image (facultative)
parser.add_argument("--conf", type=float, default=0.30, help="seuil de confiance (0 à 1)")  # confiance minimale
parser.add_argument("--iou", type=float, default=0.50, help="seuil de chevauchement pour les doublons")  # fusion
parser.add_argument("--zooms", type=float, nargs="+", default=None, help="zooms à utiliser (ex. 1 2 3)")  # zooms manuels
parser.add_argument("--chevauchement", type=float, default=0.25, help="chevauchement des tuiles (0 à 0.5)")  # recouvrement
args = parser.parse_args()  # lit les options réellement tapées par l'utilisateur


# ----------------------------------------------------------------------------
# 4. FONCTIONS UTILES
# ----------------------------------------------------------------------------
def positions_tuiles(longueur, tuile, pas):
    """Renvoie les positions de départ des tuiles le long d'un côté de l'image."""
    if longueur <= tuile:  # si l'image est plus petite qu'une tuile...
        return [0]  # ...une seule tuile suffit, qui commence à 0
    positions = list(range(0, longueur - tuile, pas))  # tuiles régulièrement espacées
    positions.append(longueur - tuile)  # dernière tuile collée au bord pour ne rien oublier
    return positions  # liste des positions de départ


def analyser(morceau, decalage_x, decalage_y, echelle=1.0, part_max=None):
    """Exécute le modèle sur une image ou une tuile et renvoie ses détections.

    decalage_x, decalage_y : position du morceau dans l'image (pour replacer les objets)
    echelle               : si le morceau a été agrandi, facteur pour revenir à l'original
    part_max              : si donné, ignore les objets plus grands que cette part du morceau
    """
    resultat = model.predict(  # lance le modèle YOLO
        morceau,  # l'image ou la tuile à analyser
        imgsz=REPERE,  # le modèle la redimensionne toujours en 640 px (notre repère)
        conf=args.conf,  # ignore les objets sous le seuil de confiance
        retina_masks=True,  # masques à la résolution du morceau (contours plus précis)
        verbose=False,  # n'affiche pas les messages internes de YOLO
    )[0]  # on analyse une seule image, donc on prend le premier résultat
    detections = []  # liste qui va recevoir les objets trouvés
    if resultat.masks is None:  # si aucun objet n'a été trouvé...
        return detections  # ...on renvoie une liste vide
    hauteur, largeur = morceau.shape[:2]  # dimensions du morceau analysé
    boites = resultat.boxes.xyxy.cpu().numpy()  # boîtes (x1, y1, x2, y2) de chaque objet
    scores = resultat.boxes.conf.cpu().numpy()  # score de confiance de chaque objet
    classes = resultat.boxes.cls.cpu().numpy().astype(int)  # numéro de catégorie de chaque objet
    masques = resultat.masks.data.cpu().numpy() > 0.5  # masques binaires (True = pixel du déchet)
    for boite, score, classe, masque in zip(boites, scores, classes, masques):  # pour chaque objet...
        x1 = max(0, math.floor(boite[0]))  # bord gauche arrondi vers le bas, sans sortir du morceau
        y1 = max(0, math.floor(boite[1]))  # bord haut arrondi vers le bas
        x2 = min(largeur, math.ceil(boite[2]))  # bord droit arrondi vers le haut
        y2 = min(hauteur, math.ceil(boite[3]))  # bord bas arrondi vers le haut
        if x2 <= x1 or y2 <= y1:  # boîte vide (cas très rare)...
            continue  # ...on l'ignore
        if part_max and (x2 - x1) * (y2 - y1) > part_max * largeur * hauteur:  # objet trop grand pour ce zoom...
            continue  # ...ignoré : c'est la passe globale qui s'occupe des gros objets
        gx1 = max(0, math.floor(x1 / echelle + decalage_x))  # bord gauche dans l'image originale
        gy1 = max(0, math.floor(y1 / echelle + decalage_y))  # bord haut dans l'image originale
        gx2 = min(W, max(gx1 + 1, math.ceil(x2 / echelle + decalage_x)))  # bord droit (au moins 1 px de large)
        gy2 = min(H, max(gy1 + 1, math.ceil(y2 / echelle + decalage_y)))  # bord bas (au moins 1 px de haut)
        morceau_masque = masque[y1:y2, x1:x2].astype(np.uint8)  # partie du masque dans la boîte (économise la mémoire)
        morceau_masque = cv2.resize(morceau_masque, (gx2 - gx1, gy2 - gy1),  # ramène le masque à l'échelle...
                                    interpolation=cv2.INTER_NEAREST) > 0  # ...de l'image originale (True/False)
        pixels = int(morceau_masque.sum())  # surface réelle de l'objet en pixels
        if pixels == 0:  # masque vide (objet trop petit après redimensionnement)...
            continue  # ...on l'ignore
        detections.append({  # on garde l'objet avec toutes ses informations
            "boite": (gx1, gy1, gx2, gy2),  # position (entière) dans l'image originale
            "score": float(score),  # confiance du modèle
            "classe": int(classe),  # catégorie (0 à 6)
            "masque": morceau_masque,  # forme exacte de l'objet, à l'intérieur de sa boîte
            "pixels": pixels,  # surface de l'objet en pixels
        })
    return detections  # renvoie tous les objets trouvés


def fusionner(detections):
    """Supprime les doublons : un même objet vu par plusieurs passes ou tuiles.

    On compare les MASQUES (les vrais pixels de l'objet) et non les boîtes :
    un petit déchet posé dans la boîte d'un grand objet, sans le toucher,
    n'est donc PAS supprimé.
    """
    detections = sorted(detections, key=lambda d: d["score"], reverse=True)  # les plus sûrs en premier
    gardees = []  # objets conservés
    for det in detections:  # on parcourt les objets du plus sûr au moins sûr
        doublon = False  # par défaut, ce n'est pas un doublon
        for autre in gardees:  # on le compare aux objets déjà conservés (toutes catégories :
            a, b = det["boite"], autre["boite"]  # un même objet ne peut pas avoir 2 catégories)
            ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])  # coin haut-gauche de la zone commune des boîtes
            ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])  # coin bas-droit de la zone commune des boîtes
            if ix2 <= ix1 or iy2 <= iy1:  # les boîtes ne se touchent pas...
                continue  # ...ce ne peut pas être le même objet
            ma = det["masque"][iy1 - a[1]:iy2 - a[1], ix1 - a[0]:ix2 - a[0]]  # masque de det dans la zone commune
            mb = autre["masque"][iy1 - b[1]:iy2 - b[1], ix1 - b[0]:ix2 - b[0]]  # masque de l'autre dans la zone commune
            inter = int((ma & mb).sum())  # nombre de pixels appartenant aux DEUX objets
            union = det["pixels"] + autre["pixels"] - inter  # pixels appartenant à l'un OU l'autre
            iou = inter / union  # IoU des masques : 1 = formes identiques, 0 = aucun pixel commun
            ios = inter / min(det["pixels"], autre["pixels"])  # part du plus petit objet recouverte par l'autre
            if iou > args.iou or ios > SEUIL_IOS:  # trop de pixels en commun...
                doublon = True  # ...c'est le même objet
                break  # inutile de comparer avec les autres
        if not doublon:  # si c'est un nouvel objet...
            gardees.append(det)  # ...on le conserve
    return gardees  # liste sans doublons


# ----------------------------------------------------------------------------
# 5. CHARGEMENT DE L'IMAGE ET DU MODÈLE
# ----------------------------------------------------------------------------
chemin = Path(args.image)  # chemin de l'image donné par l'utilisateur
if not chemin.is_absolute():  # si c'est un chemin relatif (ex. "test2.jpg")...
    chemin = DOSSIER / chemin  # ...on le cherche dans le dossier du script
image = cv2.imread(str(chemin))  # lit l'image (format BGR)
if image is None:  # si la lecture a échoué...
    raise FileNotFoundError(f"Image introuvable ou illisible : {chemin}")  # ...message d'erreur clair
H, W = image.shape[:2]  # hauteur et largeur de l'image originale
cote_max = max(H, W)  # le côté le plus long de l'image
model = YOLO(DOSSIER / "best.pt")  # charge le modèle entraîné
debut = time.time()  # démarre le chronomètre

# ----------------------------------------------------------------------------
# 6. CHOIX AUTOMATIQUE DES ZOOMS SELON LA TAILLE
# ----------------------------------------------------------------------------
if args.zooms:  # si l'utilisateur a choisi ses zooms...
    zooms = sorted(set(args.zooms))  # ...on les utilise (triés, sans doublon)
elif cote_max <= LIMITE_PETITE:  # PETITE image : les objets sont petits en pixels
    zooms = [1, 2, 3, 4]  # on zoome x2, x3 et x4 pour rendre visibles même les petits fragments
else:  # GRANDE image (ex. drone) : assez de détails à résolution d'origine
    zooms = [1]  # tuiles de 640 px sans agrandissement
toutes = []  # toutes les détections, de toutes les passes
journal = []  # résumé de ce qui a été fait (pour l'affichage final)

# ----------------------------------------------------------------------------
# 7. PASSE GLOBALE : L'IMAGE ENTIÈRE (gros objets)
# ----------------------------------------------------------------------------
if cote_max < REPERE:  # image plus petite que le repère 640...
    echelle = min(FACTEUR_MAX, REPERE / cote_max)  # ...facteur pour atteindre 640 (max x4)
    grande = cv2.resize(image, None, fx=echelle, fy=echelle, interpolation=cv2.INTER_CUBIC)  # agrandissement lisse
    toutes += analyser(grande, 0, 0, echelle)  # analyse, puis ramène les objets à la taille d'origine
    journal.append(f"image entière agrandie x{echelle:.2f}")  # note pour l'affichage
else:  # image de 640 px ou plus...
    toutes += analyser(image, 0, 0)  # ...le modèle la réduit lui-même à 640 : vue d'ensemble
    journal.append("image entière")  # note pour l'affichage

# ----------------------------------------------------------------------------
# 8. PASSES PAR TUILES : UNE PAR ZOOM (objets moyens et petits)
# ----------------------------------------------------------------------------
for zoom in zooms:  # pour chaque niveau de zoom...
    tuile = int(round(REPERE / zoom))  # taille de tuile : 640 (x1), 320 (x2), 213 (x3)...
    tuile_l = min(tuile, W)  # largeur de tuile (pas plus large que l'image)
    tuile_h = min(tuile, H)  # hauteur de tuile (pas plus haute que l'image)
    if tuile_l == W and tuile_h == H:  # la tuile couvre toute l'image...
        continue  # ...c'est la même chose que la passe globale : inutile
    pas_x = max(1, int(tuile_l * (1 - args.chevauchement)))  # distance horizontale entre deux tuiles
    pas_y = max(1, int(tuile_h * (1 - args.chevauchement)))  # distance verticale entre deux tuiles
    positions_x = positions_tuiles(W, tuile_l, pas_x)  # positions horizontales des tuiles
    positions_y = positions_tuiles(H, tuile_h, pas_y)  # positions verticales des tuiles
    for y0 in positions_y:  # pour chaque ligne de tuiles...
        for x0 in positions_x:  # ...et chaque colonne
            morceau = image[y0:y0 + tuile_h, x0:x0 + tuile_l]  # découpe la tuile dans l'image originale
            limite = PART_MAX_ZOOM if zoom > 1 else None  # filtre des grands objets seulement pour les zooms x2+
            toutes += analyser(morceau, x0, y0, part_max=limite)  # le modèle l'agrandit à 640 = zoom ; on ajoute ses objets
    nb = len(positions_x) * len(positions_y)  # nombre de tuiles pour ce zoom
    journal.append(f"zoom x{zoom:g} : {nb} tuile(s) de {tuile_l}x{tuile_h}px")  # note pour l'affichage

objets = fusionner(toutes)  # supprime les doublons entre toutes les passes

# ----------------------------------------------------------------------------
# 9. DESSIN DES RÉSULTATS SUR L'IMAGE ORIGINALE
# ----------------------------------------------------------------------------
couverture = np.zeros((H, W), dtype=bool)  # carte de tous les pixels couverts par des déchets
calque = image.copy()  # copie de l'image sur laquelle on colorie les masques
for obj in objets:  # pour chaque objet conservé...
    x1, y1, x2, y2 = obj["boite"]  # sa boîte, déjà dans l'image originale
    couverture[y1:y2, x1:x2] |= obj["masque"]  # ajoute ses pixels à la carte de couverture
    nom = model.names[obj["classe"]]  # nom de la catégorie donné par le modèle
    calque[y1:y2, x1:x2][obj["masque"]] = COULEURS.get(nom, (0, 255, 255))  # colorie les pixels de l'objet
    obj["coords"] = (x1, y1, x2, y2)  # mémorise la boîte pour le dessin

resultat = cv2.addWeighted(calque, 0.45, image, 0.55, 0)  # mélange : masques semi-transparents
police = max(0.35, cote_max / 1400)  # taille du texte proportionnelle à l'image
epaisseur = max(1, int(round(police * 2)))  # épaisseur des traits proportionnelle aussi
for obj in objets:  # pour chaque objet, on dessine boîte + étiquette
    nom = model.names[obj["classe"]]  # nom brut de la catégorie
    couleur = COULEURS.get(nom, (0, 255, 255))  # couleur de la catégorie
    x1, y1, x2, y2 = obj["coords"]  # position de la boîte
    cv2.rectangle(resultat, (x1, y1), (x2, y2), couleur, epaisseur)  # dessine le contour de la boîte
    texte = f"{NOMS_AFFICHES.get(nom, nom)} {obj['score']:.2f}"  # texte : catégorie + confiance
    (tw, th), _ = cv2.getTextSize(texte, cv2.FONT_HERSHEY_SIMPLEX, police, epaisseur)  # taille du texte
    ty = max(th + 4, y1)  # place l'étiquette au-dessus de la boîte, sans sortir de l'image
    cv2.rectangle(resultat, (x1, ty - th - 4), (x1 + tw + 4, ty), couleur, -1)  # fond coloré de l'étiquette
    cv2.putText(resultat, texte, (x1 + 2, ty - 3), cv2.FONT_HERSHEY_SIMPLEX,  # écrit le texte...
                police, (255, 255, 255), epaisseur, cv2.LINE_AA)  # ...en blanc, avec lissage

# ----------------------------------------------------------------------------
# 10. SAUVEGARDE ET STATISTIQUES
# ----------------------------------------------------------------------------
dossier_sortie = DOSSIER / "runs" / "adaptatif"  # dossier des résultats
dossier_sortie.mkdir(parents=True, exist_ok=True)  # le crée s'il n'existe pas
sortie = dossier_sortie / chemin.name  # même nom de fichier que l'image d'entrée
cv2.imwrite(str(sortie), resultat)  # enregistre l'image annotée

duree = time.time() - debut  # durée totale de l'analyse
nom_de = lambda o: NOMS_AFFICHES.get(model.names[o["classe"]], model.names[o["classe"]])  # nom affiché d'un objet
comptes = Counter(nom_de(o) for o in objets)  # nombre d'objets par catégorie
surfaces = Counter()  # surface (pixels) par catégorie
for o in objets:  # pour chaque objet...
    surfaces[nom_de(o)] += o["pixels"]  # ...additionne sa surface à sa catégorie
total_pixels = sum(surfaces.values()) or 1  # surface totale (évite la division par zéro)

print(f"Image        : {chemin.name} ({W}x{H} px)")  # nom et taille de l'image
print(f"Passes       : {' | '.join(journal)}")  # ce qui a été analysé
print(f"Objets       : {len(objets)} (seuil de confiance {args.conf})")  # nombre total d'objets
for nom, n in comptes.most_common():  # pour chaque catégorie, de la plus fréquente à la moins fréquente...
    print(f"  {nom:<10} {n:>4} objets  {100 * surfaces[nom] / total_pixels:5.1f} % de la surface des déchets")  # ...détails
print(f"Couverture   : {100 * couverture.mean():.2f} % de l'image couverte par des déchets")  # part de l'image
print(f"Durée        : {duree:.1f} s")  # temps de calcul
print(f"Résultat     : {sortie}")  # où trouver l'image annotée
