# 0005. Licence : Apache 2.0 ou CeCILL-B, au choix

- **Statut** : remplacée par 0038
- **Date** : 2026-12-18
- **Tickets et PR liés** : #16

## Contexte

Le dépôt n'avait pas de licence : sans elle, personne d'autre que l'auteur n'a le droit de l'utiliser, de le modifier ni de le
redistribuer. LocalMind s'appuie sur WebFront, qui est publié sous **Apache 2.0 ou CeCILL-B, au choix de l'utilisateur**.

## Décision

Le code et la documentation de LocalMind sont publiés sous les mêmes licences que WebFront : Apache License 2.0, ou CeCILL-B
version 1, au choix. Le fichier `LICENSE` donne le texte des deux, avec l'identifiant SPDX `Apache-2.0 OR CECILL-B`.

Les poids des modèles que LocalMind exécute, et les bibliothèques téléchargées à la construction, ne sont pas couverts : ils
gardent la licence de leurs auteurs.

## Alternatives écartées

- **Apache 2.0 seule** : elle convient au monde anglophone, mais n'a pas de statut en droit français ; CeCILL-B est la licence de type BSD conçue pour lui.
- **Une licence copyleft (GPL, CeCILL)** : elle imposerait ses conditions à WebFront et aux projets qui voudraient intégrer LocalMind, sans raison tirée du projet.
- **Une licence différente de celle de WebFront** : deux régimes à comprendre pour qui utilise les deux projets.

## Conséquences

Une contribution est reçue sous ces mêmes licences. Une dépendance ajoutée doit leur être compatible. Les en-têtes de fichiers
source n'ont pas à répéter la licence : `LICENSE` fait foi.
