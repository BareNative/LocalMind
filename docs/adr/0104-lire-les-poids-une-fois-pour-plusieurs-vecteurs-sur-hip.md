# 0104. Lire les poids une fois pour plusieurs vecteurs sur HIP, sans les entrelacer

- **Statut** : proposée
- **Date** : 2026-12-26
- **Tickets et PR liés** : #427, #423, #403 ; suit l'[ADR 0075](0075-une-ligne-par-groupe-sur-les-cartes-amd-dediees.md)

## Contexte

Sur une carte AMD, un produit du tronc est limité par la lecture des poids. HIP les relisait pour chaque vecteur : les jetons d'un morceau de prompt, et
ceux que le drafter propose, payaient chacun le prix entier. Le ticket #423 rapporte un essai sur une matrice INT8 de 9 216 × 3 072 où quatre vecteurs
entrelacés coûtent 50,5 µs ensemble contre 199,8 séparément.

## Décision

- **Deux noyaux, `sharedBf16` et `sharedFp8`** (`hip/shared.hip`), lisent une ligne de poids une fois pour un à huit vecteurs. Un groupe calcule une ligne, comme
  celui d'un vecteur seul.
- **Les vecteurs restent l'un après l'autre en mémoire.** Les entrelacer n'accélère pas le produit et demande une passe de plus.
- **Les mêmes bits.** Chaque somme a les termes et l'ordre de `matvecBf16` ou de `matvecFp8`. Un jeton ne voit pas combien d'autres partagent sa lecture.
- **Les seuls formats du tronc.** Les matrices GGUF gardent leurs produits vecteur par vecteur .
- **Le fichier n'est pas donné à CUDA**, qui a ses tuiles (`cuda/tiles.cu`). Une API dit ce qu'elle sait faire par `Traits::sharedVectors` ; à zéro, l'appelant
  reprend les produits un par un.

## Mesures

Radeon AI PRO R9700 (`gfx1201`), HIP 7.1, 26 décembre 2026, carte au repos. Huit matrices synthétiques tirées d'une graine, lues à tour de rôle ; médianes, deux courses à
moins de 1 % l'une de l'autre. 9 216 × 3 072, µs pour l'ensemble des vecteurs :

| Vecteurs | BF16, ensemble | BF16, un par un | FP8, ensemble | FP8, un par un |
|---:|---:|---:|---:|---:|
| 1 | 105 | 105 | 87 | 89 |
| 2 | 106 | 170 | 94 | 159 |
| 3 | 106 | 230 | 100 | 232 |
| 4 | 108 | 290 | 109 | 303 |
| 5 | 109 | 349 | 120 | 374 |
| 6 | 108 | 408 | 131 | 448 |
| 7 | 113 | 468 | 143 | 520 |
| 8 | 124 | 528 | 155 | 592 |

En BF16, les poids sont lus à environ 530 Go/s pour un vecteur comme pour six. Une tranche de la tête (32 768 × 3 072, BF16) passe de 1 317 µs pour quatre vecteurs séparés à 334.
Le même scénario vérifie chaque ligne contre le processeur, de un à neuf vecteurs, aux adresses non alignées, et l'égalité des bits avec les produits séparés :

```
LOCALMIND_TEST_TIMING=1 build/localmind_tests --exact "HIP products of several vectors read the weights once and keep the bits of a product alone"
```

**Avec le vrai modèle**, ce noyau n'a pas été mesuré seul : [comparaison.md](../inference/comparaison.md) donne les moteurs entiers.

## Alternatives écartées

Mesurées hors du dépôt, sur la même carte, toutes avec les mêmes bits :

- **Entrelacer les vecteurs** : le produit prend le même temps, et la passe qui entrelace s'y ajoute.
- **Quatre ou huit lignes par groupe** : plus lent à tous les nombres de vecteurs. Les lignes d'un groupe se disputent les mêmes canaux.
- **Seize vecteurs à la fois** : pas mieux que deux fois huit sur les grandes matrices. Les registres vectoriels passent de 33 à 57 en BF16, de 38 à 62 en FP8, ce qui laisse moins de
  fronts d'onde en vol.

| Vecteurs par lecture | 1 | 2 | 3 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|---:|
| Registres vectoriels, BF16 | 11 | 15 | 18 | 21 | 33 | 57 |
| Registres vectoriels, FP8 | 17 | 20 | 23 | 26 | 38 | 62 |

## Conséquences

- La vérification de plusieurs propositions du drafter coûte à peine plus, dans les produits du tronc, que celle d'une seule.
- Les noyaux d'un vecteur et ceux-ci répètent la même somme : ils changent ensemble, ce que rappelle leur ligne `LLM`.
- Seule RDNA 4 a été mesurée. Les autres familles compilent les noyaux et prennent le même réglage sans l'avoir essayé.
