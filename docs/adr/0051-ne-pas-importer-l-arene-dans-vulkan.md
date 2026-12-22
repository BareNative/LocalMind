# 0051. Ne pas importer l'arène des experts dans Vulkan

- **Statut** : proposée
- **Date** : 2026-12-21
- **Tickets et PR liés** : #174, #236

## Contexte

Un expert lu dans l'arène est copié dans un tampon intermédiaire puis transféré dans la mémoire de la carte.
`VK_EXT_external_memory_host` permet de donner la mémoire de l'arène à la carte et de se passer de la première copie.
`--host-import [Mio]` le mesure ([Gpu.cpp](../../src/core/Gpu.cpp)) : alignement exigé, octets vérifiés après l'import, temps
des deux chemins, et coût d'une soumission de 4 Kio avec et sans la région importée.

## Décision

Le moteur garde le tampon intermédiaire ([ADR 0022](0022-envoi-direct-barre-rebar.md) reste inchangée). La sonde reste, pour
les autres pilotes et les suivants.

## Mesures

Radeon AI PRO R9700, RADV, Linux 7.0.0, alignement 4096 ; les octets copiés sont ceux écrits après l'import.

| Région importée | Import (une fois) | Soumission de 4 Kio | 64 Mio par le tampon | 64 Mio depuis la région |
|---:|---:|---:|---:|---:|
| aucune | — | 0,05 ms | — | — |
| 16 Mio | 0,7 ms | 0,26 ms | — | — |
| 64 Mio | 2,5 ms | 0,89 ms | 8,4 ms | 3,4 ms |
| 256 Mio | 11 ms | 3,4 ms | 10,8 ms | 5,9 ms |
| 1 Gio | 49 ms | 13 ms | 21 ms | 16 ms |
| 4 Gio | 213 ms | 53 ms | 62 ms | 58 ms |

Le transfert lui-même est plus rapide sans la copie intermédiaire, mais **chaque soumission paie la région importée**, environ
13 ms par Gio, qu'elle la lise ou non. Une arène de 8 Gio coûterait une centaine de millisecondes à chacune des soumissions
d'un jeton. Même une fenêtre de 16 Mio coûte cinq fois une soumission nue. L'explication probable, non vérifiée, est la
revalidation par le noyau des pages d'un tampon `userptr` à chaque soumission.

Sur lavapipe, sans carte, une soumission ne coûte pas plus (0,02 ms) et l'import divise le temps de copie par deux : cela ne
dit rien d'une carte.

## Alternatives écartées

- **Importer une petite fenêtre tournante** : l'import coûte 0,7 ms pour 16 Mio, plus que la copie qu'il évite (moins de
  1 ms pour un expert), et les soumissions paient quand même.

## Conséquences

Durée de vie : la région importée doit survivre au tampon et à la mémoire Vulkan qui la désignent ; la sonde la libère en
dernier. Non mesurés : Windows, macOS (MoltenVK) et les pilotes propriétaires, où le coût par soumission peut différer ; la
commande permet de le savoir.
