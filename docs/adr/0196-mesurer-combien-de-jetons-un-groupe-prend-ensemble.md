# 0196. Mesurer combien de jetons un groupe prend ensemble

- **Statut** : proposée
- **Date** : 2027-01-01
- **Tickets et PR liés** : #493 ; complète les ADR [0127](0127-prendre-jusqu-a-128-jetons-par-groupe-dans-les-produits-du-prompt.md) et [0162](0162-croiser-plusieurs-lignes-de-tuiles-dans-les-produits-d-un-prompt.md)

## Contexte

Dans les produits d'un prompt par matrices coopératives, un groupe de travail prend 64 jetons dès qu'il y en a assez. Ce nombre a été réglé sur une seule carte, la Radeon AI PRO R9700. Plus de jetons ensemble lisent les poids moins de fois, mais tiennent plus de sommes dans les registres : une autre carte peut préférer 32. Le nombre de lignes du groupe, lui, est déjà mesuré (ADR 0162), mais personne ne peut l'imposer.

L'ADR [0170](0170-choisir-chaque-optimisation-selon-le-materiel.md) demande que la machine choisisse, et que le choix puisse être imposé et soit rapporté.

## Décision

- **À l'ouverture de la carte, 64 et 32 jetons sont chronométrés pour chaque format de poids**, avec le nombre de lignes qui vient d'être retenu. Le plus rapide sert ensuite.
- **`LOCALMIND_PRODUCT_TOKENS` (32 ou 64) et `LOCALMIND_PRODUCT_ROWS` (16 ou 32) imposent la forme**, pour comparer. La description du moteur donne celle qui sert (`promptProductTokens`, `promptProductRows`).
- **Les bits ne changent pas**, quelle que soit la forme : `tests/GpuStepTests.cpp` compare les quatre.

## Mesures

Radeon AI PRO R9700 (RADV, Mesa 26.2.4), Mistral 5 Nano, prompt de 11 439 jetons, une course de chaque, mêmes réponses :

| Forme | Lecture du prompt |
|---|---:|
| Mesurée : 32 lignes, 64 jetons pour les quatre formats | 5,22 s |
| 64 jetons imposés | 5,20 s |
| 32 jetons imposés | 5,64 s |
| 16 lignes imposées | 5,53 s |

La mesure retrouve le réglage d'avant sur cette carte : rien n'y devient plus rapide. Aucune autre carte n'a été essayée.

## Alternatives écartées

- **Chronométrer les quatre formes de chaque format** : le nombre de lignes retenu avec 64 jetons pourrait ne pas être le meilleur avec 32, mais cela doublerait les essais.
- **Laisser la recherche automatique décider** : elle demande une course de l'utilisateur, alors que ces produits se chronomètrent seuls en une fraction de seconde.

## Conséquences

- Quatre essais de plus à l'ouverture d'une carte qui a des matrices coopératives.
