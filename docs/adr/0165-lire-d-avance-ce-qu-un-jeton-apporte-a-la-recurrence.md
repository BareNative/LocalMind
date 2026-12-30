# 0165. Lire d'avance tout ce qu'un jeton apporte à la récurrence GDP

- **Statut** : proposée
- **Date** : 2026-12-29
- **Tickets et PR liés** : #403, #493 ; complète l'ADR [0108](0108-etaler-la-recurrence-gdp-sur-les-sous-groupes.md)

## Contexte

Après l'ADR [0164](0164-decoder-les-experts-d-un-prompt-par-quatre.md), la récurrence des couches GDP est le deuxième poste de la carte pendant un prompt : 0,87 s sur 6 pour 11 439 jetons.

Ses jetons se suivent, chacun avec trois mises à jour de la mémoire puis une lecture. Le shader lisait une clé, attendait, la croisait avec la mémoire, lisait ensuite la valeur et la porte de la mise à jour, et attendait encore :
sept attentes par jeton. Peu de groupes de travail tournent à la fois (384), et rien d'autre ne remplit la carte pendant ce temps.

## Décision

- **`gdp_recur_wide` lit d'abord tout ce qu'un jeton apporte**, clés, valeurs, portes et requête, puis calcule. Il attend une fois par jeton.
- **Le nombre de colonnes d'une invocation et celui des mises à jour sont des constantes de spécialisation**, pour que le compilateur déroule les boucles : une branche entre les lectures et les calculs ramènerait chaque lecture à son usage.
- Le pipeline des tailles de Mistral 5 Nano est ouvert avec le périphérique ; celui d'autres tailles, à leur première rencontre.
- L'ordre des calculs ne change pas, ni les bits.

Il n'y a rien à choisir selon la carte : les lectures et les calculs sont les mêmes, seules les attentes sont regroupées.

## Mesures

Radeon AI PRO R9700, Ryzen 9 3900X, Mistral 5 Nano, les deux versions en alternance, 64 jetons générés. Les réponses sont les mêmes.

| Prompt | Lecture avant (jetons/s) | Lecture après |
|---|---:|---:|
| Prose, 11 439 jetons | 1 574 ; 1 605 | 1 656 ; 1 669 |
| Prose, 2 077 jetons | 1 270 ; 1 376 | 1 366 ; 1 360 |
| Code, 2 077 jetons | 1 244 ; 1 267 | 1 389 ; 1 388 |
| Français, 2 077 jetons | 1 240 ; 1 291 | 1 338 ; 1 403 |

Temps de la carte dans la récurrence, sur le prompt long, avec des prototypes (une course chacun) :

| Tours d'avance (quatre par jeton) | Secondes |
|---|---:|
| Aucun | 0,87 |
| 4 | 0,60 |
| 8 | 0,59 |
| 16 | 0,68 |

Aucune autre carte n'a été essayée.

## Alternatives écartées

- **Lire deux jetons d'avance** : 0,01 s de mieux, mais des tours vides quand un programme n'a qu'un jeton, comme pendant la génération.
- **Des boucles aux bornes lues à l'exécution** : 1,06 s, plus lent qu'avant. Chaque clé y prend la place de huit colonnes au lieu de deux.

## Conséquences

- Une forme rencontrée pour la première fois compile son pipeline pendant l'enregistrement d'un programme.
- Les tests couvrent les tailles de Nano et une autre forme, à deux mises à jour.
