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
