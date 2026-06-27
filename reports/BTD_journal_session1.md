# BTD - Brain Tumor Diagnosis : Journal de projet (Session 1)

## Contexte du projet

Projet de data science solo, mené pendant l'été, sur la classification de tumeurs cérébrales à partir d'images IRM. Approche pédagogique : aller étape par étape (EDA → ML classique → Deep Learning), avec un accompagnement façon "data scientist senior" plutôt que du code livré clé en main.

**Dataset** : 4 classes équilibrées — `glioma_tumor`, `meningioma_tumor`, `pituitary_tumor`, `Normal` — 1400 images par classe (1000 train / 200 test / 200 validation).

**Repo** : `BTD` (Brain Tumor Diagnosis), structure standard (`data/raw`, `data/processed`, `notebooks`, `src`, `models`, `reports`), `.gitignore` en place pour exclure données et environnement.

---

## 1. Roadmap définie

1. **Étape 0** — Comprendre le domaine médical (anatomie, imagerie)
2. **Étape 1** — EDA (exploration des données)
3. **Étape 2** — Baseline ML classique (features + Random Forest / SVM)
4. **Étape 3** — Deep Learning (CNN, transfer learning, sur Google Colab)
5. **Étape 4** — Interprétabilité (Grad-CAM) et analyse critique des erreurs

Travail prévu sur `main` directement pour l'EDA (pas de branches Git tant qu'il n'y a rien à "casser" — les branches seront utilisées à partir de l'étape ML/DL).

---

## 2. Bases anatomiques et médicales posées

| Tumeur | Origine cellulaire | Localisation | Apparence visuelle typique |
|---|---|---|---|
| **Gliome** | Cellules gliales (intra-axial) | Variable, n'importe où dans le tissu cérébral | Contours irréguliers/infiltrants, parfois zone centrale rehaussée au contraste, entourée d'œdème |
| **Méningiome** | Méninges (extra-axial) | Périphérie, contre la dure-mère/le crâne | Masse ronde, bien délimitée, contours nets |
| **Adénome pituitaire** | Hypophyse (glande pituitaire) | Toujours la même zone : selle turcique, base du cerveau, sous le chiasma optique | Petite taille, faible contraste avec le tissu sain ("effet caméléon") |

**Indices généraux de lecture d'une IRM** (radiologie) :
- Symétrie gauche/droite cassée
- Effet de masse (déplacement des ventricules, midline shift)
- Intensité de signal anormale / hétérogène
- Œdème (halo plus clair autour de la tumeur)
- Rehaussement après injection de produit de contraste (gadolinium)

---

## 3. Particularité du dataset : images en fausses couleurs

Les IRM du dataset sont en **pseudo-couleur** (palette "jet"/arc-en-ciel) plutôt qu'en niveaux de gris classiques.

- Le pseudo-coloriage remappe une intensité de gris unique vers une échelle de couleurs, utile dans certains contextes (IRM fonctionnelle, variations subtiles) mais **sans intérêt diagnostique** pour de la classification de tumeurs structurelles.
- Cette palette ne facilite pas la lecture humaine (constat personnel pendant la session) et n'apporte rien à un modèle de deep learning, qui travaille directement sur les valeurs de pixels.
- Reconvertir naïvement en niveaux de gris (conversion RGB→gris standard) serait techniquement incorrect, car la palette "jet" n'est pas alignée avec la luminosité perçue — une vraie reconversion demanderait d'inverser la palette spécifique utilisée.
- Décision provisoire : garder la couleur telle quelle pour la modélisation (le CNN s'en accommode bien), et s'appuyer sur des images IRM en gris (sources externes type Radiopaedia) pour l'apprentissage personnel de la lecture.

---

## 4. EDA réalisée

### 4.1 Inventaire du dataset
Construction d'un DataFrame pandas (`filepath`, `classe`, `split`) en parcourant l'arborescence `train/test/validation` × 4 classes avec `os.listdir()` et boucles imbriquées.

### 4.2 Distribution des classes
Confirmé : dataset parfaitement équilibré (1400 images/classe, réparties 1000/200/200 sur train/test/validation).

### 4.3 Vérification du biais de couleur ("shortcut learning")
- Hypothèse testée : une classe pourrait être systématiquement associée à une couleur (palette chaude/froide), ce qui constituerait un raccourci non médical exploitable par le modèle.
- Mesure utilisée : `moyenne(Rouge) - moyenne(Bleu)` par image, agrégée par classe.
- Résultat (échantillon de 100 images/classe) :

| Classe | Moyenne | Écart-type |
|---|---|---|
| Normal | -88.9 | 88.9 |
| glioma_tumor | -121.2 | 70.7 |
| meningioma_tumor | -90.7 | 87.5 |
| pituitary_tumor | -95.7 | 100.3 |

- **Conclusion** : écarts-types très élevés par rapport aux moyennes → forte dispersion intra-classe → la différence de moyenne observée pour `glioma_tumor` est probablement plus proche du bruit que d'un vrai biais exploitable. Risque de biais couleur jugé **faible/écarté** (analyse exploratoire, pas de test statistique formel comme une ANOVA réalisé à ce stade).

### 4.4 Vérification du biais d'orientation de coupe (en cours)
- Hypothèse testée : une classe pourrait être associée à un type de vue IRM dominant (vue de dessus / vue de face / vue de profil), ce qui serait aussi un raccourci non médical.
- Méthode choisie : inspection visuelle manuelle (pas de calcul automatique simple possible pour ce critère, contrairement à la couleur) — affichage de grilles de 20 images par classe pour estimation visuelle.
- **Statut** : étape en cours, difficulté rencontrée pour distinguer les orientations à l'œil sur les images en fausses couleurs. À reprendre.

### 4.5 Vérification du biais de position de la tumeur (non commencée)
Reste à faire : vérifier si la position de la tumeur dans l'image varie réellement selon la classe (notamment pour `pituitary_tumor`, dont la position anatomique est théoriquement très stéréotypée).

---

## 5. Hypothèses de modélisation à confronter aux résultats futurs

Discussion ouverte sur quelle classe sera la plus difficile à classifier pour le futur modèle — deux forces opposées identifiées pour `pituitary_tumor` :

- **Argument "facile"** : position anatomique très stéréotypée → risque que le modèle utilise un raccourci de position plutôt que d'apprendre la vraie apparence de la tumeur.
- **Argument "difficile"** : faible contraste avec le tissu environnant, petite taille ("effet caméléon") → vraie difficulté de reconnaissance visuelle, pour un œil humain comme potentiellement pour un modèle.

Hypothèse secondaire explorée : risque de confusion `glioma_tumor` / `pituitary_tumor` par chevauchement partiel de position (gliomes situés dans des zones profondes proches de la région pituitaire) — jugé comme un risque limité à un sous-ensemble de cas, pas un problème généralisé.

**À vérifier plus tard avec la matrice de confusion du modèle entraîné**, et idéalement avec du Grad-CAM pour confirmer si le modèle se base sur la position ou sur l'apparence réelle de la tumeur.

---

## 6. Concepts ML/DS abordés pendant la session

- Différence supervisé / non-supervisé
- Classification multi-classes
- Notion de shortcut learning / corrélation fallacieuse (analogie chat/chien avec couleur de fond)
- Distinction overfitting vs shortcut learning
- Moyenne et écart-type comme outils pour juger si un pattern observé est fiable ou trompeur
- Différence entre apprentissage supervisé et apprentissage par renforcement (RL) — RL jugé hors-sujet pour ce projet, pas de "dataset" RL au sens classique (besoin d'un environnement simulé, ex. Gymnasium)
- Importance de la distinction `data/raw` (jamais modifié) vs `data/processed`
- Usage de Git en solo : `main` direct quand rien n'est encore stable, branches dès qu'il y a quelque chose à préserver

---

## 7. Prochaines étapes

- [ ] Terminer l'inspection visuelle de l'orientation de coupe par classe
- [ ] Vérifier le biais de position de la tumeur par classe
- [ ] Continuer les cours Kaggle Learn (Python, Pandas, Intro/Intermediate ML, Data Viz, Computer Vision)
- [ ] Une fois l'EDA jugée complète : passer à l'étape 2 (baseline ML classique)
