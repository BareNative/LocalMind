# 0061. Garder sous macOS les lectures directes, sans entretien du SSD

- **Statut** : proposée
- **Date** : 2026-12-21
- **Tickets et PR liés** : #174, #253

## Contexte

Sous macOS, le moteur lit les experts par le pool de fils en lectures directes (`F_NOCACHE`,
[ADR 0013](0013-lectures-directes-des-experts.md)). Le banc a aussi les voies `dispatch_io` et `F_RDADVISE`, et
l'[ADR 0027](0027-garder-le-ssd-eveille.md) ne tient le SSD éveillé que sous Linux, faute de mesure ailleurs.

## Décision

Le moteur garde le pool de lectures directes et ne fait pas de lectures d'entretien sous macOS. `dispatch` et `rdadvise`
restent dans le banc.

## Alternatives écartées

- **`dispatch_io`** : attente plus longue que `direct` sur les motifs synthétiques (4,0 à 4,2 ms contre 3,3 en médiane),
  pas meilleure au rejeu, et plus de processeur.
- **`F_RDADVISE`, ou le cache de pages** : au rejeu d'une course, médiane presque divisée par deux et durée plus courte de
  6 %, mais plus de cinq fois le processeur, alors que la génération est ici limitée par le calcul ; sur un motif plus grand
  que la mémoire, presque aucun gain en médiane et un p95 plus long.
- **Projeter les fichiers** : les attentes les plus longues de toutes les voies.
- **Des lectures d'entretien** : le réveil coûte 0,4 à 0,8 ms après 50 ms de repos, et les demandes d'une génération sont
  rarement aussi espacées.

## Conséquences

Rien ne change dans le moteur. Ces chiffres viennent d'un seul MacBook Air M2 de 16 Go : une machine où la mémoire tient les
experts, ou dont la génération laisse le processeur libre, justifierait de les reprendre.

## Mesures

Dans le [bilan des lectures](../inference/lectures-bilan.md#macos).
