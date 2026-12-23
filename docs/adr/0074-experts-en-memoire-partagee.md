# 0074. Écrire les experts là où le GPU Apple les lit

- **Statut** : proposée
- **Date** : 2026-12-23
- **Tickets et PR liés** : #200, #174

## Contexte

Sur une puce Apple, le processeur et le GPU ont la même mémoire. Le périphérique à flux copiait pourtant chaque expert deux fois :
vers une zone de transfert, puis, par le GPU, vers une arène que lui seul atteint.

Temps médians sur un Apple M2, arènes privées et partagées en alternance (200 tours), quatre courses, d'abord au repos, puis avec
quatre fils qui lisent la mémoire à 33 à 48 Go/s :

| Opération | Privées | Partagées | Privées, fils actifs | Partagées, fils actifs |
|---|---:|---:|---:|---:|
| Ranger un expert | 0,40 à 0,61 ms | 0,09 à 0,13 ms | 0,82 à 1,02 ms | 0,25 à 0,39 ms |
| Ranger dix experts | 2,0 à 2,6 ms | 1,0 à 1,3 ms | 4,3 à 5,7 ms | 2,7 à 4,0 ms |
| Calculer dix experts | 1,9 à 5,4 ms | 1,9 à 5,5 ms | 5,5 à 5,8 ms | 5,6 à 5,9 ms |

Dans chaque course, le calcul en mémoire partagée est de 0 à 3 % plus lent.

## Décision

- Les **arènes d'experts sont partagées** : `storeExperts()` écrit en place, une fois finis les programmes et les experts en vol.
- Le **tronc reste privé** : il est écrit une fois et lu à chaque jeton.
- `Device::expertDestination()` donne l'emplacement d'un expert en mémoire du processeur, pour qu'une lecture du disque puisse y
  arriver directement (#174). Elle est vide quand le périphérique n'a pas de mémoire partagée.

## Alternatives écartées

- **Tout partager** : le tronc y perdrait jusqu'à 3 % à chaque jeton, pour un gain au seul chargement.
- **Calculer dans les fichiers projetés** (`newBufferWithBytesNoCopy`) : les quatre plages d'un expert ne se suivent pas dans le
  checkpoint, et le système pourrait les relire du disque pendant un calcul.

## Conséquences

L'ordre entre une écriture et un calcul n'est plus tenu par la file du GPU : `storeExperts()` attend, et celui qui écrit dans
`expertDestination()` doit s'assurer que rien ne lit l'emplacement. Le moteur ne lit pas encore le disque vers ces emplacements : c'est
l'objet de #174.
