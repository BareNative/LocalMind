# 0007. En-tête des fichiers sources

- **Statut** : acceptée
- **Date** : 2026-12-19
- **Tickets et PR liés** : #16

## Contexte

Un lecteur du code, humain ou outil d'assistance, ouvre un fichier sans connaître le projet : il lui faut savoir à quoi il sert,
dans quel contexte de fils d'exécution il s'appelle, s'il alloue, et ce qu'il ne doit pas casser. Les commentaires d'ouverture
de LocalMind disaient le rôle, sans forme fixe, et rien de l'auteur, de la licence ni de la date. WebFront, dont LocalMind
partage les licences et les conventions, ouvre chaque fichier par un en-tête de forme fixe.

## Décision

Chaque fichier source (C++, GLSL, Python, JavaScript, HTML, CSS) s'ouvre par le même en-tête, dans la syntaxe de commentaire du
langage (après le `#!` d'un script, après le `<!doctype>` d'une page) :

```
// SPDX-License-Identifier: Apache-2.0 OR CECILL-B
// Author: Ambroise Leclerc
// Created: 2026-12-18
//
// LocalMind — core
// Role: ce que fait le fichier, en une phrase.
// Thread: any | single | thread-safe | worker-safe | … | Alloc: none | heap | heap-init | …
// LLM: ce qu'un outil d'assistance doit savoir avant de le modifier.
```

- `Author` est l'auteur du fichier et `Created` sa date de création, prise dans l'historique git (le premier commit qui l'ajoute).
- La zone (`core`, `app`, `shaders`, `tests`, `tools`, `ui`) suit le dossier.
- `Thread` dit qui peut appeler : `any` (valeurs et fonctions pures), `single` (l'appelant sérialise), `thread-safe` (synchronisé
  en interne), `worker-safe` (appelé depuis des fils de travail), ou une phrase quand le fichier a ses propres fils.
  `Alloc` dit si le fichier alloue : `none`, `heap`, `heap-init` (à la construction ou au chargement seulement).
- `LLM` donne les liens à tenir à jour (un fichier jumeau, une ADR, un test de référence) et les pièges.
- Un commentaire plus long qui suit l'en-tête reste : l'en-tête n'en est que l'entrée. Les fichiers générés portent l'en-tête
  dans leur générateur (`tools/gen_unicode.py`).

## Alternatives écartées

- **Le rôle seul, en texte libre** : c'était la situation, et rien n'y disait les fils d'exécution ni les liens à tenir.
- **Un en-tête plus long avec le texte de la licence** : `LICENSE` fait foi (ADR 0005) ; l'identifiant SPDX suffit aux outils.

## Conséquences

Un nouveau fichier reçoit son en-tête dès sa création, avec la date du jour. Les lignes `Thread`, `Alloc` et `LLM` sont des
affirmations : on les révise quand le fichier change de contexte d'appel.
