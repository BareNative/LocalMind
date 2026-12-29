# 0115. Partager dans un groupe d'invocations tout ce qui n'est pas une somme dans l'ordre

- **Statut** : proposée
- **Date** : 2026-12-28
- **Tickets et PR liés** : #408 ; prolonge l'[ADR 0084](0084-lire-avant-d-additionner.md)

## Contexte

L'ADR 0084 lit un paquet de valeurs avant de les additionner. Des repères de temps autour de chaque étape montrent que l'attention éparse prenait encore
4,6 ms sur les 27,5 ms d'un jeton de Mistral 5 Nano, et le routeur 0,9 ms, pour très peu de données. Trois causes :

- une seule invocation parcourait des centaines de valeurs pendant que les autres l'attendaient : le softmax d'une tête, les tranches de l'histogramme de la sélection, les 64 candidats du routeur ;
- chaque valeur de l'attention relisait le poids, la position, l'échelle et le mot de codes que ses trois voisines lisaient aussi ;
- une condition d'arrêt dans la boucle des sommes annulait le paquet : le compilateur (ACO, dans RADV) redescendait chaque lecture dans la branche qui l'utilise, et chaque tour attendait de nouveau la mémoire. Son assembleur le montre.

## Décision

- **Tout ce qui n'est pas une somme se partage entre les invocations du groupe** : maximum, exponentielles, comparaisons. La somme reste à une seule, dans le même ordre, qui prend ses termes dans la mémoire partagée.
- **Une invocation calcule les quatre valeurs d'un mot de codes**, qu'elle décode par une table du groupe.
- **Aucune branche entre les lectures d'un paquet et leurs sommes** : ce qui dépasse la fin compte pour zéro.
- **Le routeur garde les scores dans les registres** : chaque invocation propose le meilleur de sa part, et seule celle qui est choisie recommence.

Aucun bit ne change. Le scénario « Speed of the steps of a GPU program » mesure maintenant aussi la sélection, l'attention sur des positions choisies et le routeur ; les empreintes sont les mêmes avant et après.

## Mesures

Radeon AI PRO R9700 (RADV), chaque étape cent fois de suite, la meilleure de vingt séries :

| Étape | Avant | Après |
|---|---:|---:|
| Attention éparse, 2 048 positions, 16 têtes | 313 µs | 202 µs |
| Attention éparse, 1 024 positions choisies parmi 2 048 | 179 µs | 124 µs |
| Sélection de 1 024 scores parmi 2 048 | 174 µs | 48 µs |
| LayerNorm, 128 valeurs | 15,3 µs | 7,5 µs |
| Routeur, 10 experts parmi 512 | 35 µs | 28 µs |

Mistral 5 Nano, réglages par défaut, 256 jetons générés, une course par texte, mêmes textes : de 36,1–36,6 à 38,4 jetons par seconde en français, de 36,4–36,5 à 39,0 pour la prose, de 36,2–36,4 à 38,9 pour le code.

## Alternatives écartées

- **Lire une seule fois par groupe le poids et l'échelle d'une position** : le compilateur en fait des lectures scalaires, une par une. L'attention passait à 544 µs.
- **Additionner par sous-groupes** : plus rapide sans doute, mais dans un autre ordre, qui dépendrait de la carte (ADR 0084).
- **Le même paquet pour les scores de l'indexeur**, par seize valeurs au lieu de quatre : 24,5 µs au lieu de 18,5. Il garde sa forme.

## Conséquences

Un shader qui additionne dans une boucle suit les deux règles, celle-ci et celle de l'ADR 0084. Le gain sur d'autres cartes n'est pas mesuré. HIP, CUDA et Metal gardent leurs noyaux.
