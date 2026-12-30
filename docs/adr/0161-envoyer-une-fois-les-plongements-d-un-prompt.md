# 0161. Envoyer une seule fois les plongements d'un prompt

- **Statut** : proposée
- **Date** : 2026-12-29
- **Tickets et PR liés** : #403 ; complète les ADR [0123](0123-garder-sur-la-carte-les-flux-d-un-prompt.md), [0137](0137-enregistrer-la-suite-d-un-bloc-pendant-le-precedent.md) et [0159](0159-lire-les-premiers-resultats-d-un-programme-avant-sa-fin.md)

## Contexte

Depuis l'ADR 0159, la carte n'attend presque plus à l'intérieur d'un morceau de prompt. Elle attendait encore environ 0,5 s sur 9,8 entre les morceaux :

- Tous les flux d'un jeton commencent par son plongement. L'hôte l'écrivait une fois par flux, puis le tout passait par une mémoire partagée allouée pour l'occasion : environ 0,27 s.
- La dernière suite d'un morceau n'était enregistrée qu'une fois les précédentes terminées, parce qu'elle demandait d'abord au drafter un calcul à part : environ 0,19 s.

## Décision

- **L'hôte envoie chaque plongement une fois, et la carte le copie dans chaque flux.** `Program::copyRows()` copie des lignes régulièrement espacées en une étape.
- **Le calcul du drafter passe au début du morceau.** Il ne dépend que du morceau précédent. La dernière suite est alors enregistrée d'avance, comme les autres, et lit les mêmes plongements que la première.

## Mesures

Radeon AI PRO R9700, Ryzen 9 3900X, Mistral 5 Nano, `--run`, une course par case, en alternance. Les textes sont les mêmes.

| Prompt | Lecture avant (jetons/s) | Lecture après |
|---|---:|---:|
| Prose, 11 439 jetons | 1 165 | 1 222 |
| Prose, 2 077 jetons | 1 026 | 1 044 |
| Code, 2 077 jetons | 1 015 | 1 043 |

## Alternatives écartées

- **Remplir la mémoire partagée avec plusieurs fils** : elle resterait plus grande que nécessaire, et son allocation coûte autant que son remplissage.

## Conséquences

- La mémoire de l'hôte qui sert à lire un prompt diminue d'autant.
- HIP, CUDA, Metal et Direct3D 12 font une copie par ligne : c'est à mesurer si ces backends lisent de longs prompts ainsi.
