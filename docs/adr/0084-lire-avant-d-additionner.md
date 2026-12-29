# 0084. Dans un shader, lire les valeurs avant de les additionner

- **Statut** : proposée
- **Date** : 2026-12-24
- **Tickets et PR liés** : #307, #305 ; précise les ADR 0004 et 0018

## Contexte

Une somme dans l'ordre attend chacun de ses termes. Quand la boucle lit une valeur puis l'ajoute, chaque tour attend une lecture de la mémoire de la
carte. Le compilateur ne déroule pas une boucle dont la longueur est un paramètre.

Des repères de temps posés autour de chaque étape l'ont montré : dans un jeton de Mistral 5 Nano, la norme coûtait 2,8 ms et le mélange des flux,
qui touche autant de valeurs, 0,3 ms. La récurrence GDP, qui parcourt douze fois les 128 valeurs d'une clé, prenait 7,4 ms par jeton.

## Décision

**Une boucle qui additionne dans l'ordre lit d'abord un paquet de 4 à 16 valeurs, puis les additionne.** L'ordre des sommes ne change pas, donc les bits
non plus. Un scénario chronomètre chaque étape et imprime une empreinte de ce qu'elle rend : deux versions d'un shader qui font les
mêmes sommes impriment la même.

La récurrence fait aussi en un seul parcours la mise à jour d'une ligne et sa lecture par la clé suivante, et ne garde plus la ligne en mémoire
privée. Elle demande des clés d'un multiple de 8 valeurs ; sinon, le mélangeur reste au processeur.

| Étape, aux dimensions de Mistral 5 Nano | Avant | Après |
|---|---:|---:|
| Récurrence GDP | 231 µs | 50 µs |
| Attention éparse, 2048 positions, 16 têtes | 909 µs | 241 µs |
| Scores de l'indexeur, 2048 positions | 39 µs | 23 µs |
| RMSNorm | 16 µs | 6 µs |
| Arrondi FP8 | 12 µs | 5 µs |

Radeon AI PRO R9700 (RADV, Mesa 26.2.4). Le modèle entier, à cache d'experts fixé et avec les mêmes jetons, passe de 29,7 et 29,9 à 37,1 et 37,6 jetons par
seconde, en deux courses alternées.

## Alternatives écartées

- **Laisser faire le compilateur** : il ne sait pas que la longueur est petite et fixe.
- **Additionner en parallèle**, par sous-groupes : plus rapide encore, mais c'est un autre ordre des sommes, qui dépendrait de la largeur des sous-groupes de la carte.
- **Fondre l'écriture des flux, leur lecture, la norme et l'arrondi en une étape**, comme la référence : le résiduel entier ne prend plus que 0,8 ms par jeton.
  Les barrières ainsi épargnées ne sont plus ce qui coûte.

## Conséquences

Un nouveau shader qui additionne dans une boucle suit cette forme. HIP, CUDA et Metal ont les mêmes boucles, dans leurs propres noyaux : ils ne sont pas changés
ici. Le gain sur une autre carte n'est pas mesuré.
