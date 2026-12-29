# 0117. Garder dans les registres les entrées des experts pour plusieurs lignes

- **Statut** : proposée
- **Date** : 2026-12-28
- **Tickets et PR liés** : #408 ; prolonge les ADR 0083 et 0115

## Contexte

Le produit d'un expert (`routed_expert.comp`) donnait une ligne à chaque groupe d'invocations sur les cartes où chaque invocation prend des colonnes à son tour (ADR 0083). Une invocation lisait
donc, pour 32 poids, 16 octets de codes et 128 octets d'entrées : huit fois plus d'entrées que de codes, relues à chaque ligne.

## Décision

- Sur ces cartes, un groupe d'invocations calcule **huit lignes**. Une invocation charge ses 32 entrées une fois, dans ses registres, puis les codes et les échelles des huit lignes, puis fait
  les sommes.
- Il n'y a **aucune branche entre les lectures et les sommes** (ADR 0115) : les lignes au-delà de la dernière sont calculées comme la dernière, et leur résultat n'est pas écrit.
- L'ordre des sommes d'une ligne ne change pas, donc les bits non plus. Les autres cartes gardent leur chemin.

## Mesures

Radeon AI PRO R9700, Vulkan. Le banc `stepSpeed` calcule dix experts, chaque fois d'autres que ceux que le cache de la carte peut avoir ; le résumé des bits est le même partout.

| Lignes par groupe | Temps de l'étape |
|---|---:|
| 1, entrées relues (avant) | 85,9 µs |
| 1, entrées gardées | 95,7 µs |
| 2 | 81,1 µs |
| 4 | 83,3 µs |
| **8** | **76,9 et 76,7 µs** |
| 16 | 82,7 µs |
| 32 | 211,0 µs |

Dans le moteur, avec Mistral 5 Nano, sur le texte en prose (256 jetons, une course de chaque), entre une et huit lignes par groupe : de 42,8 à 44,5 jetons/s sans le drafter, de 47,4 à 49,0 avec. Seize
lignes donnent 43,8 et 49,8 : rien qui les départage de huit.

## Alternatives écartées

- **Calculer la valeur d'un code au lieu de la lire dans une table.** Le compilateur fait de la table des lectures en mémoire, et il semblait que ce soit la limite. Deux décodages arithmétiques
  ont donné 93 à 95 µs et 91 à 93 µs à quatre et huit lignes : plus lents que la table.
- **Une condition par ligne dans la boucle** : 280 à 926 µs, chaque lecture descendant dans sa branche.

## Conséquences

- La constante de spécialisation `ROWS` de ce shader n'est plus celle des autres produits : `rowsOfExpert()` la donne, et les nombres de groupes en dépendent.
- Le même shader pour une carte à 64 lignes par groupe ne change pas.
