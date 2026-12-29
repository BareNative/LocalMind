# 0083. Séparer les réglages libres d'un shader de son arithmétique

- **Statut** : proposée
- **Date** : 2026-12-23
- **Tickets et PR liés** : #314, #305 ; précise les ADR 0004 et 0075

## Contexte

Les noyaux de la référence gardent leurs réglages dans des tables par forme et par carte. Ici, une seule constante, `ROWS`, disait à la fois
combien de lignes calcule un groupe de travail et comment ses invocations se partagent les colonnes : par plages à 64 lignes, à tour de rôle en
dessous. Le premier choix ne change aucun résultat. Le second fixe l'ordre des sommes, donc les derniers bits. Un réglage trouvé sur
une carte semblait donc toujours changer les bits.

## Décision

**Une constante de spécialisation est soit libre, soit arithmétique**, et le shader le dit à côté d'elle.

| Constante | Nature | Pourquoi |
|---|---|---|
| `ROWS`, les lignes d'un groupe | libre | chaque ligne a ses propres sommes partielles |
| `inTurn`, le partage des colonnes | **arithmétique** | il fixe quelles valeurs s'additionnent ensemble |
| `HALTABLE`, l'arrêt sur un drapeau | libre | ne change que ce qui est calculé, pas comment |
| `activationAt`, la place d'une table | libre | une adresse |
| Les 64 invocations d'un groupe | arithmétique, et fixe | 64 sommes partielles, ajoutées dans leur ordre |

- Une constante **libre** peut changer d'une carte à l'autre, ou d'une forme à l'autre. Un scénario compare les octets, pas une tolérance.
- Une constante **arithmétique** a une valeur par défaut par famille de cartes et se change comme une arithmétique : contre le
  processeur (ADR 0004), avec une ADR.
- De 1 à 63 lignes, les produits du tronc et des experts donnent **les mêmes bits**. 64 lignes gardent les plages de colonnes, qui conviennent aux
  puces intégrées (#35).
- Toutes les constantes d'un pipeline sont dans une seule structure (`Constants`), dont chaque pipeline est fait. Un pipeline ne sort pas du
  périphérique ouvert : aucun cache ne peut donc rendre celui d'autres valeurs.

**Nous ne gardons pas de réglage par forme.** Il a été cherché, et n'apporte rien sur la seule carte mesurée. Temps d'un produit parmi dix, poids
hors du cache, le meilleur de soixante passes, Radeon AI PRO R9700 (RADV, Mesa 26.2.4), en µs :

| Forme | 1 ligne | 2 | 3 | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FP8, 768 × 3072 | 21,0 | 21,9 | 22,4 | 17,6 | 23,9 | 52,8 | 103,8 | 275 |
| FP8, 3072 × 3072 | 28,1 | 27,4 | 27,4 | 29,5 | 31,0 | 79,5 | 105 | 277 |
| FP8, 8192 × 3072 | 56,0 | 54,4 | 59,1 | 55,1 | 57,3 | 63,8 | 82,4 | 380 |
| FP8, 3072 × 8192 | 56,8 | 59,8 | 56,5 | 60,6 | 72,1 | 99 | 170 | 714 |
| BF16, 512 × 3072 | 13,9 | 13,8 | 14,7 | 16,2 | 21,5 | 34 | 61 | 171 |
| BF16, 4096 × 4096 | 62 | 68 | 62 | 70 | 67 | 67 | 83 | 602 |
| BF16, 12288 × 4096 | 168 | 176 | 169 | 179 | 236 | 179 | 176 | 664 |
| BF16, 4096 × 12288 | 169 | 185 | 170 | 179 | 178 | 177 | 250 | 905 |
| Un expert | 17,1 | 16,1 | 16,3 | 15,6 | 16,6 | 15,9 | 20,4 | 44,8 |

De 1 à 4 lignes, les écarts sont de l'ordre de la dispersion, sans qu'une forme préfère nettement un autre nombre. `rowsPerGroup` reste donc un seul réglage, gardé avec les
résultats de la machine (ADR 0028).

## Alternatives écartées

- **Une table par forme et par carte, comme la référence** : des valeurs à entretenir pour des écarts que la mesure ne distingue pas.
- **Donner `inTurn` au choix de l'utilisateur** : il choisirait entre deux arithmétiques sans gain à en attendre, puisque les plages sont plus lentes à
  peu de lignes, et le tour de rôle à 64.
- **Le tour de rôle partout** : à 64 lignes, il fait perdre près de la moitié de la génération d'un modèle dense sur la R9700 (`docs/inference/lignes.md`), et
  rien n'est mesuré sur une puce intégrée.

## Conséquences

Le nombre de lignes d'une carte peut être changé en dessous de 64 sans toucher à ses réponses. Une nouvelle constante de shader doit dire sa nature.
À revoir si une autre carte montre une forme qui demande son propre nombre : `ROWS` étant libre, le lui donner ne demandera qu'un pipeline de plus.
