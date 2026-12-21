# 0050. Lire les experts à la demande, sans regroupement, tri ni anticipation

- **Statut** : proposée
- **Date** : 2026-12-21
- **Tickets et PR liés** : #174, #235

## Contexte

#174 propose de comparer les lectures à la demande avec la déduplication, le regroupement des extents voisins, un ordre par
échéance et une anticipation bornée d'après l'usage ou les co-occurrences, en comptant les octets tardifs, annulés et
inutiles. Le routeur d'un bloc a besoin de la sortie du précédent (ADR 0015) : anticiper, c'est prédire.

## Décision

Le moteur continue de lire les experts à la demande, dans l'ordre du routeur, et de joindre les demandes d'un même expert.
`--schedule-routes` ([lm.readsched](../../src/core/ReadSchedule.cppm)) rejoue ces questions sur tout enregistrement, sans
modèle ni carte : la décision se revoit sur d'autres courses.

## Mesures

Une course de Mistral 5 Nano (160 jetons, arène de 8 Gio, cache de la carte de 6768 experts), 1916 demandes à l'arène,
964 lectures ; machine de l'[ADR 0049](0049-io-uring-mesure-et-ecarte.md).

- **Regroupement** : 2 lectures sur 964 touchent une autre de la même demande (0,2 % de demandes au disque en moins).
- **Ordre** : 624 demandes sont déjà dans l'ordre du fichier. Trier par position ne change pas l'attente (trois courses du
  banc, `--by-position` : p50 0,70 contre 0,70 ms sur l'enregistrement, 1,66 contre 1,66 ms en synthétique).
- **Échéances** : le moteur attend une demande avant de faire la suivante, il n'y a rien à ordonner entre elles.
- **Déduplication** : déjà faite par l'arène.
- **Anticipation de la couche suivante** (experts absents de l'arène et de la carte), décidée quand la couche courante est
  passée, qu'elle ait demandé quelque chose à l'arène ou non :

L'anticipation est supposée partir en même temps que les lectures de la couche courante, sans les ralentir : c'est
l'hypothèse la plus favorable, et « à temps » est un majorant.

| Prédiction | Profondeur | Lectures anticipées à bon escient | dont à temps (part de toutes les lectures) | Octets utiles | Octets inutiles |
|---|---:|---:|---:|---:|---:|
| Usage | 1 | 14 | 6 (0,6 %) | 0,05 Go | 10,3 Go |
| Usage | 8 | 28 | 13 (1,3 %) | 0,09 Go | 20,9 Go |
| Ce qui a suivi | 1 | 18 | 9 (0,9 %) | 0,06 Go | 5,6 Go |
| Ce qui a suivi | 8 | 23 | 10 (1,0 %) | 0,08 Go | 7,8 Go |

La prédiction voit moins de 3 % des lectures, et la moitié trop tard : quand une couche est entièrement servie par la carte,
l'hôte arrive à la suivante en quelques microsecondes, au plus 0,2 ms, moins qu'une lecture (0,7 ms). La course lit 3,2 Go :
anticiper lirait de 2,7 à 7,5 fois plus au total pour éviter au plus une lecture sur soixante-dix. Le compte n'a pas
d'« annulé » : l'horizon est d'une couche, une lecture non utilisée est inutile.

## Alternatives écartées

- **Apprendre la prédiction sur d'autres sessions** (profil d'usage) : le compte de la course est déjà un majorant
  raisonnable de l'usage, et les co-occurrences apprises en cours de route gaspillent moins sans arriver plus tôt.

## Conséquences

Pas de lectures anticipées, donc pas d'événement de fin de lecture dans l'enregistrement (la version 2 envisagée par
l'ADR 0040 n'est pas nécessaire). À revoir avec un prédicteur meilleur : la commande le mesure.
