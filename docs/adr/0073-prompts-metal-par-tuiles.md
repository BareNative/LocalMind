# 0073. Lire les prompts sur Metal par nos tuiles, sans MLX ni opérations tensorielles

- **Statut** : proposée
- **Date** : 2026-12-23
- **Tickets et PR liés** : #200, #194

## Contexte

Un prompt envoie jusqu'à 32 vecteurs à la même matrice, et l'encodeur de vision, des milliers. Le noyau Metal écrit d'après celui
de HIP relisait toute la matrice à chaque vecteur. #200 demande de sonder les opérations tensorielles de Metal 4 et d'évaluer MLX
pour ces segments.

Temps médians sur un Apple M2, entrées en flottants de 32 bits, poids en BF16. La machine servait à autre chose en même temps :
d'une course à l'autre, un même cas a varié d'une fois et demie.

| Produit | Un vecteur à la fois | Tuiles de 8 × 4 | `matmul2d` de Metal 4 | MLX 0.33.0 |
|---|---:|---:|---:|---:|
| 32 vecteurs, BF16, 4096 × 4096 | 27,9 ms | 2,8 à 3,4 ms | 1,8 à 2,9 ms | 3,4 ms |
| 32 vecteurs, BF16, 12288 × 4096 | 66,4 ms | 6,1 à 8,6 ms | 4,5 à 4,8 ms | 8,2 ms |
| 32 vecteurs, BF16, 4096 × 12288 | 82,1 ms | 6,5 à 7,2 ms | 3,8 à 5,1 ms | 8,8 ms |
| 32 vecteurs, FP8, 3072 × 3072 | non mesuré | 2,7 à 3,1 ms | format refusé | 1,7 ms |
| 32 vecteurs, FP8, 8192 × 3072 | non mesuré | 7,5 à 8,0 ms | format refusé | 2,2 à 2,6 ms |
| 1024 vecteurs, BF16, 6144 × 2048 | non mesuré | 56 à 59 ms | 34 à 37 ms | 23 ms |
| 1024 vecteurs, BF16, 2048 × 6144 | non mesuré | 53 à 54 ms | 39 à 43 ms | 26 ms |
| Un vecteur, FP8, 3072 × 3072 | 0,87 ms | | format refusé | 0,5 à 0,6 ms |
| Un vecteur, FP8, 8192 × 3072 | 1,7 ms | | format refusé | 0,7 à 1,2 ms |

MLX a nos formats (`mxfp8`, `mxfp4`) et il est plus rapide que nous sur le FP8 et sur la vision. Mais le même vecteur n'y a pas le
même résultat seul et parmi 32 : 94 à 97 % des valeurs diffèrent, de 1e-6 au plus.

## Décision

- Deux noyaux, `matmatBf16` et `matmatFp8`, lisent **huit lignes une fois pour quatre vecteurs**. Chaque somme garde les termes et
  l'ordre du produit seul : un vecteur a les mêmes bits seul ou parmi d'autres.
- Le premier calcule aussi les matrices de l'encodeur de vision, qui n'a plus son propre noyau.
- **`matmul2d` n'est pas retenu** : il refuse les matrices FP8 à échelle par 32 poids, le format du tronc de Mistral 5, et ne dit
  pas l'ordre de ses sommes. Les noyaux classiques restent donc nécessaires.
- **MLX n'est pas retenu** comme fournisseur de segments denses ou de vision : une réponse dépendrait du découpage de son prompt.

## Alternatives écartées

- **Matrices de SIMD-group (`simdgroup_matrix`)** par blocs de 32 × 32 : 88 et 118 ms sur les deux derniers produits du tableau.
- **Tuiles plus grandes** : à 64 sommes par invocation (8 × 8, 4 × 16, 16 × 4), le temps est multiplié par trois à cinq.
- **MLX pour la vision seule**, où l'ordre des sommes est libre : 251 Mo de bibliothèque installée, un second allocateur sur la même
  mémoire (jusqu'à 352 Mo au-delà des poids pour un bloc, dont 260 gardés en cache), des copies aux frontières (0,3 ms pour 8 Mo) et
  0,2 ms par évaluation attendue. C'est beaucoup pour un calcul fait une fois par image.

## Conséquences

Les noyaux en BF16 et en FP8, seuls ou par tuiles, se modifient ensemble : `denseProducts` compare leurs bits.

L'écart avec MLX dit ce que nos noyaux peuvent encore gagner : jusqu'à trois fois sur un prompt en FP8, deux fois sur la vision. Un GPU
Apple qui a des unités dédiées à `matmul2d` peut changer ce bilan ; aucun n'a été mesuré.
