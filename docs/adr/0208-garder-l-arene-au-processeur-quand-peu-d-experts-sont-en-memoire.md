# 0208. Garder l'arène au processeur quand la plupart des experts ne sont dans aucune des deux mémoires

- **Statut** : proposée
- **Date** : 2027-01-02
- **Tickets et PR liés** : #174, #403 ; complète l'[ADR 0205](0205-faire-passer-les-experts-d-un-prompt-par-un-tampon.md) et l'[ADR 0101](0101-calculer-les-experts-absents-sur-la-carte.md)

## Contexte

Une mesure au chargement choisit qui calcule les experts absents de la carte : le processeur, ou la carte qui les lit dans l'arène. Elle
chronomètre des experts déjà en mémoire vive. Elle ne voit donc pas les arrêts pour le disque.

L'ADR 0205 le notait : sur une machine de 16 Go, une arène assez petite pour que le pilote la donne fait choisir le lien, plus lent en
génération. Cela n'arrive pas seulement à qui demande une petite arène : quand d'autres programmes occupent la mémoire au démarrage,
LocalMind en prend une petite de lui-même.

## Décision

- **Quand la carte et l'arène tiennent ensemble moins de la moitié des experts, l'arène reste au processeur**, même si le pilote peut la
  donner, et un prompt passe par le tampon de l'ADR 0205.
- **Seulement si ce tampon s'ouvre.** Sans lui, un prompt est mieux servi par une arène que la carte lit : le choix reste à la mesure.
- **Une demande explicite l'emporte** : `--missing-experts link` ou `processor` sont suivis comme avant.

## Mesures

RTX 4060 Ti 16 Go avec CUDA, Core i7-8700, 16 Go de mémoire, NVMe PCIe 3.0, Windows 11, Mistral 5 Nano. Prompt de 486 jetons, 64 jetons
écrits à température 0, `--expert-ram 3`, courses dans l'ordre retenu, lien, lien, retenu. La carte tient 3 046 experts sur 14 336.

| | Lecture du prompt (s) | Génération (jetons/s) |
|---|---:|---:|
| Arène lue par la carte (`--missing-experts link`) | 20,3 ; 21,2 | 3,89 ; 4,02 |
| Version retenue | 20,8 ; 19,3 | 5,03 ; 5,05 |

Un essai préalable, une course de chaque, donnait 3,86 contre 4,73 jetons/s avec 3 Gio, et 3,60 contre 4,41 avec 2 Gio.

**Justesse** : aucune mesure sur les textes de référence. Comme dans l'ADR 0205, les derniers bits d'une réponse dépendent de qui calcule
les experts absents.

## Alternatives écartées

- **Chronométrer aussi le disque au chargement** : son temps s'ajoute aux deux voies. Ce qui les sépare, le travail du processeur pendant
  que la carte calcule, ne se voit que dans une vraie génération, trop longue pour un chargement.
- **Toujours garder l'arène au processeur** : sur une R9700 dont les deux mémoires tiennent presque tout, la carte qui lit l'arène écrit
  bien plus vite (ADR 0205).

## Conséquences

- Le seuil de la moitié n'est pas mesuré : les essais portent sur 24 à 28 % des experts en mémoire, sur une seule machine.
- Le compte des experts en mémoire est approché : il ignore l'alignement des places de l'arène et ce que le tampon lui prend. Près du seuil,
  le choix peut donc tomber d'un côté ou de l'autre.
- La règle vaut aussi pour Vulkan et HIP, où elle n'a pas été chronométrée.
- Le petit modèle des tests a des experts si légers que le processeur y gagne toujours. `LoadOptions::missingExpertsTimes` donne donc les
  temps au lieu de les mesurer, pour que les tests voient les deux issues.
