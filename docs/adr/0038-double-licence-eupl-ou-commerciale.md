# 0038. Double licence : EUPL 1.2 ou commerciale

- **Statut** : acceptée
- **Date** : 2026-12-21
- **Tickets et PR liés** : remplace l'ADR 0005

## Contexte

LocalMind était publié sous Apache 2.0 ou CeCILL-B, au choix (ADR 0005). Ces licences permissives laissent intégrer le projet
dans un produit fermé sans contrepartie. Le projet adopte le modèle de [MduX](https://github.com/Compliatory/MduX) : une
licence libre à réciprocité, et des conditions commerciales pour qui en a besoin d'autres.

## Décision

Le dépôt est publié sous **EUPL 1.2** (`LICENSE`, identifiant SPDX `EUPL-1.2`). Le porteur du projet peut accorder, par un
accord écrit séparé, des conditions commerciales (`LICENSING.md`).

Pour que la licence commerciale reste possible, les contributions sont acceptées sur invitation et sous l'accord de
contribution de `CLA.md`, qui donne au porteur le droit de les relicencier (`CONTRIBUTING.md`).

Les versions publiées avant ce changement (jusqu'à la v0.2) restent sous Apache 2.0 ou CeCILL-B.

## Alternatives écartées

- **Garder Apache 2.0 ou CeCILL-B** : aucune réciprocité, et rien à proposer en licence commerciale.
- **GPL ou AGPL** : l'EUPL fait foi dans les langues de l'Union, est rédigée pour son droit et prévoit sa compatibilité avec
  les principales licences à réciprocité.
- **EUPL seule** : elle ferme la porte à une intégration propriétaire, même négociée.

## Conséquences

Chaque en-tête de fichier porte `SPDX-License-Identifier: EUPL-1.2`. Les binaires distribués sont accompagnés de `LICENSE` et
de `LICENSING.md`. Une dépendance ajoutée doit être compatible avec l'EUPL **et** avec une redistribution commerciale : une
dépendance à réciprocité ne l'est pas. Les pull requests non sollicitées ne sont plus acceptées.
