# 0133. Lire avec le dernier bloc d'un prompt les quelques jetons qui resteraient

- **Statut** : proposée
- **Date** : 2026-12-28
- **Tickets et PR liés** : #424 ; complète l'ADR [0109](0109-lire-les-prompts-par-blocs-de-2048-jetons.md)

## Contexte

Un prompt est lu par blocs de 2 048 jetons. Les jetons qui restent forment un bloc à eux, qui parcourt toutes les couches et demande ses propres experts : sur un prompt de 2 077 jetons, les 28 derniers prenaient 0,17 s sur 2,33,
dont 0,04 s de calcul sur la carte. Les 2 048 premiers en prenaient 2,08.

## Décision

- **La mémoire de travail a la place de 1/16 de jetons en plus d'un bloc** : 2 176 pour des blocs de 2 048.
- **Le dernier bloc prend tout ce qui reste quand cela tient dans cette place.** Les autres blocs gardent leur taille. Une taille de bloc demandée par l'utilisateur est respectée telle quelle.

Le gain dépend de la longueur du prompt : il est nul quand rien ne reste, ou quand il reste plus de 128 jetons.

## Mesures

Radeon AI PRO R9700, Ryzen 9 3900X, Mistral 5 Nano, les deux versions en alternance, une course par ligne, sur une machine occupée par ailleurs.

| Prompt | Avant (jetons/s) | Après (jetons/s) |
|---|---:|---:|
| Prose, 2 077 jetons | 895 | 927 |
| Français, 2 077 jetons | 879 | 952 |
| Code, 2 077 jetons | 849 | 946 |

Les réponses sont les mêmes.

## Alternatives écartées

- **Des blocs de 2 176 jetons partout** : le même problème revient pour un prompt un peu plus long.
- **Couper le prompt en blocs égaux** : chaque expert est lu une fois par bloc, donc le nombre de blocs coûte plus que leur taille.

## Conséquences

- La mémoire de travail grandit un peu sur la carte. Sur les courses ci-dessus, le cache d'experts garde la même taille à quelques places près (6 222 à 6 246 avant, 6 227 à 6 241 après).
- `promptChunk` et `groupedTokens`, dans la description du moteur, ne sont plus égaux : le premier est la taille d'un bloc, le second ce que la mémoire peut tenir.
