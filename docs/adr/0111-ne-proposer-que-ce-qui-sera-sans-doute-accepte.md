# 0111. Proposer sur la carte, et seulement ce qui sera sans doute accepté

- **Statut** : proposée
- **Date** : 2026-12-28
- **Tickets et PR liés** : #408 ; complète l'[ADR 0110](0110-juger-les-jetons-proposes-dans-un-seul-programme.md), et remplace la limite d'une proposition de
  l'[ADR 0025](0025-mtp-quand-la-carte-ne-garde-qu-une-partie-des-experts.md) quand la passe tient dans un programme

## Contexte

Avec la passe de l'ADR 0110, une proposition refusée coûte environ 15 ms et une acceptée en économise 17 : il en faut à peu près une bonne sur deux. Deux sur
cinq sont refusées, et en faire une coûte 6 à 8 ms, parce que le bloc du drafter passe par le processeur pour ses experts et par l'hôte entre deux étapes.

La confiance du drafter annonce le refus. Sur 472 propositions de trois textes :

| Probabilité de son premier choix | Propositions | Acceptées |
|---|---:|---:|
| moins de 0,4 | 81 | 14 % |
| 0,4 à 0,6 | 85 | 41 % |
| 0,6 à 0,9 | 116 | 54 % |
| 0,9 à 0,97 | 41 | 88 % |
| plus de 0,97 | 149 | 96 % |

## Décision

- **Une proposition est un seul programme de la carte**, de la projection d'entrée jusqu'à la tête. Les 512 experts du drafter ont leurs emplacements à eux (1,7 Go), si le
  cache du tronc en garde au moins cinq fois autant.
- **Le drafter ne lit que les 65 536 premières lignes de la tête**, un quart. Les identifiants du tokenizer suivent à peu près la fréquence ; un jeton plus rare n'est pas proposé.
- **Il écrit ses lignes de cache d'un prompt par 128 jetons**, et garde celle qu'une proposition vient de calculer.
- **Une proposition n'est jugée que si elle a 60 % de chances d'être acceptée** avec celles qui la précèdent. La suivante n'est calculée qu'au-dessus de 90 %, jusqu'à trois.
- **Le choix se fait avant le tirage**, sur ce que le drafter sait seul : à température non nulle, la distribution reste celle du tronc.
- **Le cache d'attention du drafter est en FP8 à côté d'une carte**, comme celui du tronc, alors que le modèle le demande en pleine précision. Seules les propositions en
  dépendent, pas le texte.
- **Sans passe en un programme, rien ne change** : une proposition par passe, toujours jugée.

## Mesures

Radeon AI PRO R9700, Vulkan, `--vram 26 --expert-ram 26`, prompts de 2 077 jetons, 256 jetons à température 0, en jetons/s. Trois courses sans drafter et deux avec, en alternance ; le texte est le même.

| Texte | Sans | Avec |
|---|---:|---:|
| Français | 30,4 ; 30,4 ; 30,4 | 30,9 ; 30,9 |
| Prose | 30,9 ; 30,8 ; 30,8 | 33,8 ; 33,6 |
| Code | 30,5 ; 30,3 ; 30,4 | 32,3 ; 32,3 |
| Ensemble | 30,6 ; 30,5 ; 30,5 | 32,3 ; 32,2 |

Selon les lignes de la tête que lit le drafter, une course chacune sauf la deuxième : 32 768, 31,6 ; 65 536, 32,2 et 32,3 ; 131 072, 31,8. Avec les 262 144, dans une série
précédente, 30,3 contre 30,2 sans drafter : aucun gain.

Le prompt se lit à 245 à 250 jetons/s avec le drafter (une course), contre 247 à 263 sans.

## Alternatives écartées

- **Un cache d'experts qui oublie les usages anciens** : mesuré avec une demi-vie de 64 et de 256 jetons, il ralentit la génération (28,7 et 29,9 jetons/s contre 30,4 à 30,7), parce que
  chaque remplacement coûte trois lectures par le lien.
- **Lire les experts du drafter par le lien** : non mesuré ; dix experts prendraient environ 1,6 ms à chaque proposition.
- **Des seuils plus bas** (0,5 et 0,8) : 30,1 jetons/s contre 30,6 à 30,7 (une course chacune, avant la tête réduite).

## Conséquences

- Les seuils valent pour cette carte et ce modèle ; `draftUnlikely` les lève pour les tests.
- Le planificateur laisse encore le drafter de côté à côté d'une carte : le gain n'est mesuré que sur une carte, avec Vulkan.
