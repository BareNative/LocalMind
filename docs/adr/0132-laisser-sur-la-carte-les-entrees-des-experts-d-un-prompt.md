# 0132. Laisser sur la carte les entrées des experts d'un prompt

- **Statut** : proposée
- **Date** : 2026-12-28
- **Tickets et PR liés** : #424 ; complète les ADR [0123](0123-garder-sur-la-carte-les-flux-d-un-prompt.md) et [0124](0124-enregistrer-la-suite-d-un-bloc-pendant-le-calcul-de-ses-experts.md)

## Contexte

Entre le routeur d'un bloc et ses experts, la carte attend que l'hôte ait choisi. Sur 2 048 jetons et 28 blocs, cette attente faisait 0,13 s : 0,08 pour choisir, 0,02 pour réunir les jetons de chaque expert, 0,03 pour
enregistrer et envoyer le programme. L'hôte recevait aussi l'entrée des experts (768 valeurs par jeton), l'arrondissait, puis la renvoyait telle quelle.

## Décision

- **Cette entrée reste sur la carte**, qui l'arrondit et la range là où les experts la lisent. L'hôte ne reçoit que les scores du routeur, et choisit comme avant.
- **Les jetons de chaque expert sont réunis en une passe**, au lieu d'interroger le cache pour chaque jeton. Le détail par jeton n'est établi que si quelqu'un l'enregistre ou observe les couches.
- Un prompt lu couche par couche garde l'ancien chemin, qui arrondit sur l'hôte. Les deux donnent les mêmes bits : `tests/GpuEngineTests.cpp` les compare.

L'attente tombe à environ 0,045 s.

## Mesures

Radeon AI PRO R9700, Ryzen 9 3900X, Mistral 5 Nano, les deux versions en alternance, une course par ligne, sur une machine occupée par ailleurs.

| Prompt | Avant (jetons/s) | Après (jetons/s) |
|---|---:|---:|
| Français, 2 077 jetons | 755 | 821 |
| Prose, 2 077 jetons | 782 | 811 |
| Code, 2 077 jetons | 759 | 812 |
| Prose, 11 439 jetons | 752 | 781 |

Les réponses sont les mêmes.

## Alternatives écartées

- **Choisir les experts sur la carte** : son exponentielle n'a pas les bits de celle de l'hôte, donc les poids des experts non plus. Les réponses changeraient, et il faudrait les juger pour 0,03 s.
