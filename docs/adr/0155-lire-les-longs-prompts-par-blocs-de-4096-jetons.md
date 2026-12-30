# 0155. Lire les longs prompts par blocs de 4 096 jetons

- **Statut** : proposée
- **Date** : 2026-12-29
- **Tickets et PR liés** : #403, #424, #493 ; remplace la taille des blocs de l'ADR [0109](0109-lire-les-prompts-par-blocs-de-2048-jetons.md)

## Contexte

Quand la carte calcule chaque expert une fois pour tous les jetons d'un bloc, un expert qui lui manque traverse le lien une fois par bloc. Avec des blocs de 2 048 jetons, un prompt de 11 439 jetons lit 155 Go par le lien. Strata prend jusqu'à 4 096 jetons à la fois.

## Décision

- **Un bloc compte jusqu'à 4 096 jetons**, au lieu de 2 048, plus un seizième pour le petit reste d'un prompt.
- **La taille est toujours divisée par deux tant que sa mémoire de travail dépasse un seizième du budget de la carte** : une petite carte garde donc des blocs plus courts, sans réglage.
- `--prompt-chunk` impose toujours une taille plus courte.

## Mesures

Radeon AI PRO R9700, Mistral 5 Nano, `--run`, prompts d'environ 11 400 jetons, 256 jetons générés. Une course par case, deux pour la prose :

| Prompt | Lecture, 2 048 (jetons/s) | Lecture, 4 096 | Génération, 2 048 | Génération, 4 096 |
|---|---:|---:|---:|---:|
| Prose | 1 114 ; 1 109 | 1 176 ; 1 168 | 76,2 ; 71,1 | 74,8 ; 74,5 |
| Français | 1 110 | 1 166 | 83,9 | 84,3 |
| Code | 1 087 | 1 170 | 84,5 | 83,7 |
| Français, sans les moteurs de copie | 1 015 | 1 120 | | |

Le prompt de prose ne lit plus que 87 Go par le lien. Les textes sont les mêmes. Un prompt de moins de 2 176 jetons est lu comme avant.

## Alternatives écartées

- **Des blocs encore plus longs** : non essayés. La place double à chaque fois, et la moitié des lectures par le lien est déjà évitée.

## Conséquences

- Le cache de la carte perd 86 emplacements sur 7 233.
- Un bloc annulé est perdu en entier, comme avant, mais il est deux fois plus long : environ 3,5 s de lecture sur cette carte. L'annulation reste vue entre deux couches.
- Une seule carte a été mesurée. Un lien plus lent devrait y gagner davantage.
