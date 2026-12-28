# 0138. Une seule plage pour des étapes côte à côte et régulières

- **Statut** : proposée
- **Date** : 2026-12-28
- **Tickets et PR liés** : #424 ; complète l'ADR [0137](0137-enregistrer-la-suite-d-un-bloc-pendant-le-precedent.md)

## Contexte

Pour poser ses barrières, l'enregistrement d'un programme Vulkan tient la liste des plages lues et écrites depuis la dernière, et chaque étape la parcourt. Les plages qui se touchent n'en font qu'une. Celles des sélections (`topK`) ne se touchent pas : chaque jeton a la place d'un cache plein et n'en
utilise que le début. La liste gagnait donc plusieurs plages par jeton, et le coût croissait comme le carré de leur nombre : pour 2 048 jetons, 26 ms des 44 que prend une suite avec attention creuse. Même enregistrée un bloc d'avance (ADR 0137), elle finissait après la carte.

## Décision

- **Entre des étapes déclarées côte à côte (`abreast`), une plage qui suit celle de l'étape précédente la prolonge, même s'il reste un vide entre elles.** La liste garde quelques plages, quel que soit le nombre de jetons.
- La plage tenue couvre plus que ce qui a été touché. Elle ne peut donc pas faire manquer une barrière ; au pire, elle en ajoute une.

## Mesures

Radeon AI PRO R9700, Ryzen 9 3900X, Mistral 5 Nano, les deux versions en alternance, avec les moteurs de copie (ADR 0134), sur une machine occupée par ailleurs.

| Prompt | Lecture avant (jetons/s) | Lecture après |
|---|---:|---:|
| Prose, 11 439 jetons (deux courses) | 935 ; 944 | 1 028 ; 1 037 |
| Prose, 2 077 jetons | 1 101 | 1 110 |
| Français, 2 077 jetons | 1 116 | 1 128 |
| Code, 2 077 jetons | 1 112 | 1 132 |

Les réponses sont les mêmes. Sur les prompts courts, l'écart est de l'ordre du bruit : la sélection n'y sert que pour les derniers jetons.

## Alternatives écartées

- **Un seul envoi pour plusieurs jetons** (un rang de groupes de travail par jeton) : essayé, il ne change rien à la vitesse, seul ou avec cette décision, et complique trois shaders.
- **Ne plus vérifier les étapes côte à côte entre elles** : une déclaration fausse ne serait plus rattrapée par une barrière.

## Conséquences

- Le coût de l'enregistrement est proportionnel au nombre d'étapes.
