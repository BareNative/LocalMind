# 0146. Charger une fois les entrées de quelques jetons

- **Statut** : proposée
- **Date** : 2026-12-29
- **Tickets et PR liés** : #408 ; étend aux matrices du tronc l'[ADR 0117](0117-garder-les-entrees-des-experts-pour-plusieurs-lignes.md)

## Contexte

Une passe qui juge des propositions lit les poids du tronc une seule fois pour ses jetons. Le deuxième et le troisième coûtaient chacun 4 ms, mais le quatrième 7,5 ms, comme chacun des suivants.

Pour chaque ligne d'une matrice, une invocation relisait en effet les entrées de tous les jetons. Avec quatre jetons, seize octets d'entrées pour un octet de poids : la carte attendait ses caches, pas sa mémoire.

## Décision

- **Une invocation charge une fois les entrées de tous les jetons, et s'en sert pour quatre lignes.** Les sommes restent les mêmes, dans le même ordre : les bits ne changent pas.
- **Quatre lignes** quand les invocations prennent les colonnes à tour de rôle. Ce nombre est libre au sens de l'[ADR 0083](0083-reglages-libres-et-arithmetique-des-shaders.md) ; il a été mesuré sur une seule carte.
- **Jusqu'à huit jetons partagent une lecture**, au lieu de quatre.
- Un jeton seul garde son shader, comme les cartes où un groupe calcule 64 lignes.

## Mesures

Radeon AI PRO R9700, matrice de 9 216 × 3 072, en microsecondes, mêmes bits avant et après :

| Jetons | BF16, avant | après | Entiers sur un octet, avant | après |
|---:|---:|---:|---:|---:|
| 1 | 92 | 93 | 45 | 45 |
| 2 | 95 | 93 | 46 | 46 |
| 4 | 98 | 93 | 74 | 46 |
| 8 | 151 | 95 | 149 | 55 |

Mistral 5 Nano, 700 jetons à température 0, une course chacune, en jetons/s, mêmes réponses :

| Texte | Tronc entier, avant | après | Par défaut, avant | après |
|---|---:|---:|---:|---:|
| Prose | 82,4 | 84,1 | 57,5 | 58,4 |
| Code | 82,4 | 84,4 | | |
| Français | 89,4 | 94,5 | | |
| Réécriture de code | 113,2 | 129,0 | 78,0 | 80,1 |

## Alternatives écartées

- **Une, deux, huit, seize ou trente-deux lignes** : à une ligne, les entiers restent lents dès trois jetons ; à deux, à partir de huit ; au-delà de quatre, deux jetons coûtent jusqu'au double, sans doute parce que les registres débordent.
- **Les tuiles de 32 jetons** : elles calculent 32 sommes quel que soit le nombre de jetons.

## Conséquences

- Une passe plus longue ne coûte presque plus que ses experts : le nombre de propositions et les seuils du drafter sont à revoir.
- Une largeur BF16 qui n'est pas multiple de 16 garde l'ancien chemin.
- Le pilote compile 24 pipelines de plus au chargement.
