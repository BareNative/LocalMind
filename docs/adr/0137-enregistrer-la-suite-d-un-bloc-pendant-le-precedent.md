# 0137. Enregistrer la suite d'un bloc pendant que la carte calcule le précédent

- **Statut** : proposée
- **Date** : 2026-12-28
- **Tickets et PR liés** : #424 ; modifie l'ADR [0124](0124-enregistrer-la-suite-d-un-bloc-pendant-le-calcul-de-ses-experts.md)

## Contexte

Depuis l'ADR 0124, l'hôte enregistre ce qui suit les experts d'un bloc pendant que la carte les calcule. Cela suffit quand cette suite est courte. Quand elle contient une attention creuse sur 2 048 jetons, l'hôte y passe environ 60 ms,
alors que la carte finit ces experts en 14 : elle attendait la différence, environ 0,3 s par bloc de 2 048 jetons à partir du deuxième.

## Décision

- **La suite d'un bloc, jusqu'au routeur du suivant, est un programme à part, enregistré pendant que la carte exécute la suite précédente.** Elle ne dépend pas des experts choisis : seuls son contenu et ses adresses sont fixés à l'enregistrement, ses données sont lues à l'envoi.
- Ce qui dépend du choix (les produits des experts et leur mélange) reste enregistré après le routeur, et tient en peu d'étapes.
- La dernière suite n'est pas enregistrée d'avance : elle demande d'abord au drafter un travail sur la carte.
- Les appareils gardent un programme préparé de plus (`preparedPlaces` passe de 7 à 8), pour ne pas prendre la place de ceux de la génération.

## Mesures

Radeon AI PRO R9700, Ryzen 9 3900X, Mistral 5 Nano, les deux versions en alternance, une course par ligne, avec les moteurs de copie (ADR 0134), sur une machine occupée par ailleurs.

| Prompt | Lecture avant (jetons/s) | Lecture après |
|---|---:|---:|
| Prose, 11 439 jetons | 899 | 944 |
| Prose, 2 077 jetons | 1 067 | 1 122 |
| Français, 2 077 jetons | 1 066 | 1 098 |
| Code, 2 077 jetons | 1 035 | 1 101 |

Les réponses sont les mêmes.

## Alternatives écartées

- **Enregistrer sur plusieurs fils** : les étapes d'un programme dépendent des précédentes pour leurs barrières.

## Conséquences

- Un envoi de plus par bloc, et la mémoire d'un programme préparé de plus.
- L'enregistrement d'une attention creuse peut rester plus long que la suite précédente : l'ADR [0138](0138-une-plage-pour-des-etapes-regulieres.md) en traite la cause.
