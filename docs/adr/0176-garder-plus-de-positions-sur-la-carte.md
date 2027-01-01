# 0176. Garder plus de positions sur la carte quand elle a de la place

- **Statut** : proposée
- **Date** : 2026-12-31
- **Tickets et PR liés** : #403, #493 ; change la valeur par défaut de l'[ADR 0018](0018-programmes-gpu.md), applique l'[ADR 0170](0170-choisir-chaque-optimisation-selon-le-materiel.md)

## Contexte

Les couches d'attention creuse gardent sur la carte les clés et les valeurs de 32 768 positions. Au-delà, la conversation continue sur le processeur, sans programme ni lecture groupée du prompt : avec Mistral 5 Nano, un prompt de 39 000 jetons attendait son premier jeton deux minutes, puis la réponse venait à 19 jetons/s. Le réglage `contextTokens` ne changeait que le plan affiché, pas cette limite.

## Décision

- **Sans choix, le moteur garde 32 768 positions, et double ce nombre tant que tous les caches d'attention tiennent dans un vingt-quatrième de la mémoire laissée aux experts**, sans dépasser ce que le modèle sait lire. Une carte de 32 Go en garde 131 072 pour Mistral 5 Nano ; une carte de 16 Go reste à 32 768.
- **`contextTokens` (`--context`) fixe ce nombre** quand il est donné. En dessous de 32 768, il ne change que le plan : raccourcir le contexte ne doit pas ralentir une conversation.
- **Le périphérique dit la mémoire de travail qu'il accepte** (`mostWorkingFloats()`). Quand elle serait dépassée, le moteur réduit d'abord les morceaux de prompt, puis le cache, comme quand la mémoire manque, au lieu de renvoyer toutes les couches au processeur.
- La description du moteur donne le nombre retenu (`cachePositions`).

## Mesures

Ryzen 9 3900X, Radeon AI PRO R9700, Mistral 5 Nano, API, 256 jetons à température 0. Avant : une course, sans celle du plus long. Après : deux courses, dans les deux ordres.

| Prompt | Premier jeton avant | Après | Génération avant (jetons/s) | Après |
|---|---:|---:|---:|---:|
| 39 155 jetons | 125 s | 21,6 à 22,7 s | 19 | 85 à 90 |
| 103 041 jetons | non mesuré | 73,8 à 74,0 s | non mesuré | 78 à 91 |

Les 131 072 positions prennent 0,8 Go au lieu de 0,2, la place d'environ 175 experts sur 7 150. Les textes courts y perdent environ 1 %, à peine plus que l'écart entre deux courses. 262 144 positions leur coûteraient 2 à 3 %.

## Alternatives écartées

- **131 072 positions partout** : sur une carte de 16 Go, les experts y perdraient bien plus, pour des conversations que peu de gens ont.
- **Agrandir le cache quand une conversation déborde** : le plus juste, mais la mémoire de travail et le cache d'experts seraient à refaire pendant une requête. À reprendre si 131 072 positions ne suffisent pas.
- **Garder les positions en trop sur l'hôte et les lire par le bus** : chaque jeton note toutes les positions, donc les lirait toutes.

## Conséquences

- Une conversation qui dépasse le nombre retenu ralentit toujours autant.
- Le plan compte encore 32 768 positions par défaut. Le moteur, lui, part de la mémoire qui reste, et donne moins de places aux experts.
- Le seuil d'un vingt-quatrième a été choisi sur une seule carte.
