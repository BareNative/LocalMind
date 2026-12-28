# 0136. Décoder une fois chaque clé pour quatre têtes de l'attention creuse

- **Statut** : proposée
- **Date** : 2026-12-28
- **Tickets et PR liés** : #424 ; prolonge les ADR [0084](0084-lire-avant-d-additionner.md) et [0121](0121-charger-une-fois-par-tete-ce-que-ses-valeurs-ponderees-partagent.md)

## Contexte

Sur un prompt de 11 439 jetons, l'attention creuse prenait 2,9 s des 14,4 s de lecture : 2,02 pour lire les positions retenues, 0,89 pour les noter par l'indexeur. Toutes les têtes comparent leur requête à la même clé, mais chacune
la relisait et la décodait. De plus, une somme faite dans l'ordre attend chacun de ses termes : une seule tête par invocation laissait la carte attendre.

## Décision

- **Une invocation calcule les produits de quatre têtes à la fois avec une position**, dans l'indexeur (`indexer_scores.comp`) et dans la première passe de l'attention (`sparse_attend.comp`). La clé est lue et décodée une fois pour les quatre.
- **Chaque tête garde l'ordre de ses additions.** Les réponses ne changent pas.
- La première passe de l'attention est lancée par position, et non plus par tête et par position.

## Mesures

Radeon AI PRO R9700, Ryzen 9 3900X, Mistral 5 Nano, les deux versions en alternance, une course par ligne, avec les moteurs de copie (ADR 0134), sur une machine occupée par ailleurs.

| Étape, prompt de 11 439 jetons | Avant (s) | Après (s) |
|---|---:|---:|
| Lecture des positions retenues | 2,02 | 1,21 |
| Notation par l'indexeur | 0,89 | 0,25 |

| Prompt | Lecture avant (jetons/s) | Lecture après |
|---|---:|---:|
| Prose, 11 439 jetons | 808 | 897 |
| Prose, 2 077 jetons | 1 016 | 1 034 |
| Français, 2 077 jetons | 993 | 1 053 |
| Code, 2 077 jetons | 995 | 1 023 |

Les textes générés sont les mêmes.

## Alternatives écartées

- **Toutes les têtes d'un coup** : le nombre de têtes dépend du modèle, et la taille d'un vecteur ne dépasse pas quatre.

## Conséquences

- Les autres backends ont leurs propres noyaux et ne changent pas. La même idée peut y être essayée.
