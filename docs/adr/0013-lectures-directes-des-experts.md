# 0013. Lire par E/S directes les experts qui ne tiennent pas en RAM

- **Statut** : proposée
- **Date** : 2026-12-19
- **Tickets et PR liés** : #3

## Contexte

Les fichiers de poids sont projetés en mémoire (`mmap`) : le cache de pages tient lieu de niveau RAM et le fichier de niveau SSD.
Quand la RAM ne peut pas garder tous les experts (16 Go sur Mac, 32 Go sur PC, contre 45 Gio d'experts pour Mistral 5 Nano),
chaque expert absent coûte des défauts de page, sans prise sur la lecture anticipée ni sur le parallélisme.

Dans le checkpoint, les quatre tenseurs d'un expert (`w1`, ses échelles, `w2`, ses échelles) se suivent dans un même fichier,
sur 3 342 336 octets (vérifié sur les 14 848 experts de Mistral 5 Nano) : un expert se lit d'un seul tenant.

## Décision

Quand le plan de placement laisse des experts sur le SSD, le moteur ne lit plus les experts routés du tronc par la projection
mémoire : un petit pool de threads les lit par E/S directes (`O_DIRECT`, `F_NOCACHE`, `FILE_FLAG_NO_BUFFERING`), une lecture par
expert, dans une arène dont la taille est la part de RAM que le plan leur donne. L'arène garde les experts les plus demandés.
`--expert-ram <Gio>` fixe sa taille (0 : projection mémoire).

La projection mémoire reste le chemin de référence (ADR 0004) : les octets lus sont les mêmes, et les logits sont comparés bit à
bit entre les deux chemins. Le tronc, la tête et les experts du brouillon restent projetés. Un checkpoint dont les tenseurs d'un
expert ne se suivent pas reste entièrement projeté. Un système de fichiers qui refuse les lectures directes est lu à travers le
cache.

## Alternatives écartées

- `madvise` sur la projection : indications que le noyau est libre d'ignorer, sans équivalent commun aux trois systèmes, et sans
  contrôle de ce qui est évincé.
- `io_uring`, `IOCP` : une file par système ; au plus dix experts manquent par couche, ce qu'un pool de huit threads couvre.
- Lire aussi le tronc par E/S directes : il est lu à chaque token et doit de toute façon tenir en mémoire.

## Conséquences

LocalMind choisit ce qui reste en RAM et lit les experts en parallèle. En contrepartie, l'arène est de la mémoire que le système
ne peut pas reprendre, contrairement au cache de pages, et les experts que le cache de pages détenait déjà sont relus.

## Mesures

Ryzen 9 3900X, Radeon AI PRO R9700, modèle sur un NVMe PCIe 4.0 ; Mistral 5 Nano, 128 tokens générés, arène de 1 à 20 Gio,
20,6 Gio lus sur le SSD en 6 595 lectures. La sonde du disque (`--bench`) donne 6,6 Go/s avec huit lectures en parallèle.

| Ce qui est mesuré | Débit |
| --- | --- |
| Pendant la génération (ligne de commande) | 3,6 à 3,9 Go/s |
| Arène préparée, 2 à 3 experts demandés à la fois, sans pause (micro-mesure) | 4,7 à 5,5 Go/s |
| Les mêmes, après 10 ms sans lecture (micro-mesure) | 2,0 à 2,4 Go/s |
| Emplacements neufs, dont les défauts de page tombent pendant la lecture (micro-mesure) | 2,4 Go/s |

Une couche n'a que deux ou trois experts absents en moyenne, et le mixer sépare ces rafales : le disque n'est pas occupé en
continu et repart d'un état de repos. Le débit de la sonde n'est donc pas atteint. L'arène est préparée à l'ouverture pour que
les défauts de page ne s'y ajoutent pas.

## Mesures sous Windows

i7-8700, 16 Go de RAM, RTX 4060 Ti 16 Go, NVMe PCIe 3.0 (Crucial P1), MSVC ; Mistral 5 Nano (44,6 Gio d'experts), 80 tokens
générés à température 0, sonde du même jour : 1,75 Go/s en séquentiel, 1,41 à 1,57 Go/s avec huit lectures en parallèle.

| Experts routés | Arène (experts) | tokens/s | Lus sur le SSD | Débit SSD pendant la génération |
| --- | --- | --- | --- | --- |
| Fichiers projetés (`--expert-ram 0`), deux courses | — | 1,22 et 1,24 | non compté | non compté |
| Arène de 8 Gio | 2 566 | 2,58 | 9,2 Go | 1,26 Go/s |
| Arène de 4 Gio | 1 283 | 2,45 | 13,9 Go | 1,34 Go/s |

Ici l'arène double la vitesse, à l'inverse de la machine Linux ci-dessus, dont les 96 Gio de RAM laissent le cache de pages
tenir tout le modèle. Le débit pendant la génération atteint 80 à 95 % de celui de la sonde en parallèle.

**Découper la lecture d'un expert** en 4 ou 8 morceaux lus par autant de threads, pour occuper davantage la file du disque
quand une couche n'a que deux ou trois experts absents, a été essayé et écarté : le débit tombe de 1,26-1,28 à 0,80-0,84 Go/s
(4 morceaux) et 0,72 Go/s (8). Un disque plus rapide n'a pas été essayé.

Ces mesures datent d'avant la compilation des noyaux AVX2 avec MSVC (le processeur calculait alors les experts en
scalaire). Refaites avec : 3,46 tokens/s avec une arène de 8 Gio, 2,94 avec 4 Gio, 1,42 avec les fichiers projetés ; débit
SSD pendant la génération de 1,25 à 1,29 Go/s, pour 1,59 Go/s à la sonde en parallèle. La conclusion ne change pas.
