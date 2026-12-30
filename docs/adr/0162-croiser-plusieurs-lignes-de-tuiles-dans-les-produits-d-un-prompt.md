# 0162. Croiser plusieurs lignes de tuiles dans les produits d'un prompt

- **Statut** : proposée
- **Date** : 2026-12-29
- **Tickets et PR liés** : #403, #493 ; remplace en partie l'ADR [0127](0127-prendre-jusqu-a-128-jetons-par-groupe-dans-les-produits-du-prompt.md), complète les ADR [0099](0099-lire-les-prompts-par-matrices-cooperatives.md) et [0139](0139-ne-reserver-que-peu-de-memoire-partagee.md)

## Contexte

Les produits par matrices coopératives sont le premier poste de la carte pendant la lecture d'un prompt : environ 1,0 s sur 2,0 pour 2 077 jetons. Un groupe de travail calculait 16 lignes pour 32, 64 ou
128 jetons. Les poids n'étaient donc lus qu'une fois pour tous les jetons du groupe, mais les entrées des jetons l'étaient une fois pour 16 lignes : 576 fois pour une matrice de 9 216 lignes.

## Décision

- **Un groupe calcule 48 lignes pour 64 jetons** : trois tuiles de poids croisent quatre tuiles d'entrées, chacune lue une fois pour les douze produits. Les jetons qui restent passent par groupes de 32, et
  les matrices de moins de 48 lignes gardent 16 lignes. Les groupes de 128 jetons disparaissent.
- **La carte choisit.** À l'ouverture, `measureTiles()` chronomètre 16 et 48 lignes pour chaque format (BF16, FP8, entiers) et garde la plus rapide des deux formes. `Device::productRows()` dit laquelle, et la
  description du moteur la donne (`promptProductRows`).
- **Les bits d'un jeton ne changent pas**, quelle que soit la forme : ses sommes suivent le même ordre. C'est ce qui permet de mesurer, à la différence du choix entre tuiles et matrices coopératives
  (ADR 0099). `tests/GpuStepTests.cpp` compare les deux formes bit pour bit.
- **Une tuile de sommes entière est écrite directement dans la sortie.** Seules celles que le bord d'une matrice ou d'un morceau coupe passent par la mémoire partagée.

## Mesures

Radeon AI PRO R9700, Ryzen 9 3900X, Mistral 5 Nano, les deux versions en alternance, avec les moteurs de copie. Les réponses sont les mêmes.

| Prompt | Lecture avant (jetons/s) | Lecture après | Temps de lecture |
|---|---:|---:|---:|
| Prose, 11 439 jetons | 1 212 ; 1 215 | 1 351 ; 1 343 | 9,43 → 8,49 s |
| Prose, 2 077 jetons | 1 018 ; 997 | 1 110 ; 1 124 | 2,06 → 1,86 s |
| Code, 2 077 jetons | 999 ; 1 042 | 1 145 ; 1 138 | 2,04 → 1,82 s |
| Français, 2 077 jetons | 1 014 ; 1 060 | 1 154 ; 1 153 | 2,00 → 1,80 s |
| Prose, 2 077 jetons, sans `--whole-trunk` | 1 050 ; 1 056 | 1 133 ; 1 110 | 1,98 → 1,85 s |

Ces chiffres ont été relevés avant l'ajout de la mesure à l'ouverture, qui retient la même forme sur cette carte : 0,13 ms contre 0,24 en BF16, 0,20 contre 0,38 en FP8 comme en entiers.

Temps de la carte dans ces produits, par ses horodatages, pour 2 077 jetons de prose (une course par forme) :

| Lignes × jetons | Entiers et FP8 | BF16 (sans `--whole-trunk`), le FP8 déjà en 48 × 64 |
|---|---:|---:|
| Avant : 16 × 64 pour les entiers, 16 × 128 pour les autres | 0,90 s | 0,77 s |
| 32 × 64 | 0,66 s | 0,60 s |
| **48 × 64** | **0,59 à 0,61 s** | **0,53 s** |
| 64 × 64 | 0,60 s | 0,54 s |
| 48 × 128 pour le FP8 | 0,90 s | |

## Alternatives écartées

- **64 lignes** : rien de mieux que 48, et des registres de plus.
- **128 jetons avec plus de 16 lignes** : plus lent ; un groupe tient alors trop de registres pour que la carte en mène assez de front.
- **Des sous-groupes de 32 fils plutôt que de 64** : aussi rapides avec 32 lignes, deux fois plus lents avec 48, et les produits des experts y perdent.
- **Fixer 48 lignes pour toutes les cartes** : seule celle-ci a été mesurée, et le bon nombre dépend des registres de chacune.

## Conséquences

- L'ouverture d'un appareil chronomètre quelques produits de plus, et crée neuf formes de pipelines au lieu de quatre, en plus des trois de base.
- Sur un pilote sans matrices coopératives, rien ne change.
