# 0109. Lire les prompts par blocs de 2 048 jetons, et le tronc par morceaux de 256

- **Statut** : proposée
- **Date** : 2026-12-27
- **Tickets et PR liés** : #403, #424, #428 ; remplace la taille des morceaux de l'[ADR 0102](0102-lire-les-prompts-par-grands-morceaux.md)

## Contexte

L'ADR 0102 a retenu 512 jetons par bloc : à 2 048, les experts allaient plus vite mais « le reste du modèle ralentissait d'autant ». Ce reste avançait par 32 jetons,
avec un aller-retour par la mémoire centrale à chaque morceau. Les ADR 0107 et 0108 l'ont accéléré ; la mesure est à refaire.

## Décision

- **Un morceau du tronc a 256 jetons au plus**, choisis au chargement : la moitié, le quart, jusqu'à 32, si sa mémoire de travail dépasse un seizième du budget. Sur une petite
  carte, les experts valent mieux que des morceaux plus longs.
- **Un bloc du prompt a 2 048 jetons**, avec la même règle ; `promptChunk` monte jusqu'à 4 096. Un expert absent traverse le lien une fois par bloc.
- **4 096 usages d'experts** gardent leurs valeurs cachées à la fois, au lieu de 512.

## Mesures

Même machine que l'ADR 0107, une course par ligne :

| Prompt | Morceau | Bloc | Jetons/s | Experts lus par le lien |
|---:|---:|---:|---:|---:|
| 2 077 | 32 | 512 | 215 | 53 Go |
| 2 077 | 256 | 512 | 235 | 53 Go |
| 2 077 | 256 | 1 024 | 260 | 33 Go |
| 2 077 | 256 | 2 048 | 261 | 23 Go |
| 11 439 | 256 | 2 048 | 229 | 129 Go |

Avant ces trois décisions, la médiane de neuf courses était de 124 et de 95 jetons/s pour ces deux prompts. Strata lit à 928 et 1 021 : l'écart passe de 7,5 et 10,8 fois
à 3,6 et 4,5 fois.

## Conséquences

- L'annulation reste vue entre deux couches, donc plusieurs fois par seconde, mais un bloc dure jusqu'à huit secondes : ce qu'il a lu est perdu.
- Les tests qui veulent une carte presque pleine calculent leur budget sur la place réellement prise, puisque la mémoire de travail suit le budget.
- Restent, sur huit secondes : environ 2,8 s hors de la carte, 2,0 dans les experts et 1,9 dans les produits du tronc.
