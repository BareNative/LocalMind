# 0163. Lire les poids et les entrées par lignes de cache entières

- **Statut** : proposée
- **Date** : 2026-12-29
- **Tickets et PR liés** : #403, #493 ; remplace en partie l'ADR [0162](0162-croiser-plusieurs-lignes-de-tuiles-dans-les-produits-d-un-prompt.md), complète l'ADR [0099](0099-lire-les-prompts-par-matrices-cooperatives.md)

## Contexte

Après l'ADR 0162, les produits d'un prompt faisaient environ 12 billions de multiplications par seconde. La même boucle sans aucune lecture en fait 50 sur la même carte : le temps se passait à lire.

Une tuile de 16 × 16 prend 16 valeurs dans chacune de 16 lignes éloignées en mémoire, soit 16 ou 32 octets d'une ligne de cache de 128. La tuile suivante reprend la même ligne de cache, mais plus
tard : une unité de calcul mène des dizaines de groupes de front, et son premier cache (32 Kio) n'a pas la place de garder leurs lignes d'ici là. C'est l'explication qui nous paraît tenir ; les mesures
ci-dessous montrent l'effet, pas la cause.

## Décision

- **Les entrées sont rangées par tuiles.** `pack_tokens.comp` écrivait les jetons l'un après l'autre ; il écrit maintenant chaque tuile de 16 jetons et 16 colonnes d'un seul bloc de 512 octets.
- **Les poids d'une ligne de cache sont lus ensemble** : quatre tuiles de BF16, ou quatre blocs de 32 colonnes en FP8 et en entiers, avant les produits qui s'en servent. Les poids gardent leur
  disposition, que les produits d'un jeton seul lisent aussi.
- **La grande forme passe de 48 à 32 lignes** : avec ces lectures, c'est la plus rapide. La mesure à l'ouverture compare désormais cette forme à la petite, 16 lignes et une tuile à la fois.
- **Une matrice dont la largeur n'est pas un multiple de 128 octets garde la petite forme.**
- **Les bits ne changent pas** : seul l'ordre des lectures change, pas celui des sommes. `tests/GpuStepTests.cpp` compare les deux formes.

## Mesures

Radeon AI PRO R9700, Ryzen 9 3900X, Mistral 5 Nano, les deux versions en alternance, deux courses, mêmes réponses.

| Prompt | Lecture avant (jetons/s) | Lecture après | Temps de lecture |
|---|---:|---:|---:|
| Prose, 11 439 jetons | 1 339 ; 1 331 | 1 490 ; 1 493 | 8,57 → 7,67 s |
| Prose, 2 077 jetons | 1 098 ; 1 112 | 1 241 ; 1 236 | 1,88 → 1,68 s |
| Code, 2 077 jetons | 1 114 ; 1 103 | 1 260 ; 1 271 | 1,87 → 1,64 s |
| Français, 2 077 jetons | 1 074 ; 1 091 | 1 263 ; 1 293 | 1,92 → 1,63 s |

Temps de la carte dans ces produits, par ses horodatages, pour les 11 439 jetons (une course par forme) :

| Lignes × jetons | Entrées par tuiles seules | Et poids par lignes de cache |
|---|---:|---:|
| 16 × 64 | 2,27 s | 1,67 s |
| **32 × 64** | 2,08 s | **1,45 s** |
| 48 × 64 | 2,18 s | 1,56 s |
| 32 × 128 | 2,09 s | 1,46 s |

L'ADR 0162 en était à 2,6 s environ.

## Alternatives écartées

- **Deux lignes de cache à la fois** : 1,60 s. Une demie, essayée avec la garde ci-dessous : 1,52 s.
- **Accepter toutes les largeurs par une garde dans la boucle** : 1,87 s, presque tout le gain perdu. Aucune matrice du tronc de Mistral 5 Nano n'en a besoin.
- **Ranger aussi les poids par tuiles** : les produits d'un jeton seul les lisent ligne par ligne. Il faudrait les réécrire ou garder deux copies des poids.
- **Des travaux d'experts de 32 à 64 jetons au lieu de 16** : décoder les poids moins souvent n'y rapporte rien, un travail de 32 jetons coûte deux travaux de 16.

## Conséquences

- La place des entrées rangées ne change pas de taille, seulement d'ordre : `pack_tokens.comp` et les trois shaders vont ensemble.
- 48 lignes restent un peu plus rapides pour les poids BF16 non arrondis (1,48 contre 1,50 s) : trop peu pour une forme de plus.
