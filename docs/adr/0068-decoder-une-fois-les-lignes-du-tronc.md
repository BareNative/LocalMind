# 0068. Décoder une fois les lignes du tronc pour plusieurs vecteurs, sans fusion hors d'AVX2

- **Statut** : proposée
- **Date** : 2026-12-22
- **Tickets et PR liés** : #312

## Contexte

`matmulBf16` et `matmulFp8`, qui appliquent une matrice du tronc aux vecteurs d'un lot (lecture du prompt, encodeur d'images),
décodaient chaque ligne de nouveau pour chaque vecteur. Sans AVX2, donc sur ARM et dans les binaires compilés sans
`-march=native`, le produit d'un vecteur est en plus une seule chaîne d'additions, dont l'ordre fait partie du contrat
(ADR 0004) : le processeur attend chaque addition avant la suivante.

En les comparant, les bits de Clang sur ARM changeaient avec la façon dont il vectorisait la boucle : `total += w * x` lui laisse
le choix de fusionner ou non la multiplication et l'addition, et il ne faisait pas le même pour un vecteur et pour seize.

## Décision

- **Plusieurs vecteurs par ligne décodée** : trois avec AVX2 (leurs douze accumulateurs et un poids tiennent dans seize
  registres), et jusqu'à seize sans, leurs valeurs entrelacées une fois pour tout le produit. L'ordre des additions de chaque
  vecteur ne change pas.
- **Hors des registres AVX2, la multiplication est arrondie avant l'addition**, chacune dans son instruction C++ : les
  compilateurs, tels que le projet les règle, ne fusionnent pas au-delà d'une expression. C'est ce que donnait déjà le produit
  d'un vecteur sur le M2 : mêmes bits qu'avant pour des matrices de 32 à 6 144 colonnes.

Le produit d'un seul vecteur garde son propre code : il reste la référence. Un scénario compare les deux bit pour bit, de un à
quarante vecteurs.

## Alternatives écartées

- **Fusionner partout avec `std::fma`** : sur un x86 compilé sans FMA, c'est un appel de fonction par poids ; et la référence
  changerait.
- **Additionner sur ARM dans l'ordre d'AVX2**, comme les experts ([ADR 0057](0057-produit-mxfp4-neon-dans-l-ordre-d-avx2.md)) :
  cela devrait accélérer aussi le produit d'un seul vecteur, mais change les bits de la référence. C'est une autre décision.

## Conséquences

Le gain ne porte que sur les lots : la génération un token à la fois ne change pas. Sans AVX2, un produit alloue une copie
entrelacée de ses vecteurs.

## Mesures

Scénario `Speed of the trunk products over several vectors` avec `LOCALMIND_TEST_TIMING=1` (512 × 3 072, un fil, meilleure de
quinze passes), Apple M2, µs par vecteur :

| Vecteurs | BF16 seul | BF16 ensemble | FP8 seul | FP8 ensemble |
| --- | --- | --- | --- | --- |
| 2 | 1 327 | 684 | 1 368 | 691 |
| 4 | 1 328 | 353 | 1 368 | 431 |
| 8 | 1 328 | 173 | 1 369 | 252 |
| 16 | 1 328 | 93 | 1 369 | 153 |

**Dans le moteur**, même machine (16 Go), Mistral 5 Nano, `--cpu --mtp off --int8-experts --expert-ram 1 --temperature 0`, un
prompt de 93 tokens et 8 tokens générés, dix paires dans l'ordre alterné, chacune depuis un dossier de données vide ; mêmes
textes. Médianes, et médiane des rapports après / avant avec son intervalle à 95 % (rééchantillonnage) :

| Mesure | Avant | Après | Rapport |
| --- | --- | --- | --- |
| Lecture du prompt | 67,1 s | 25,7 s | 0,38 [0,36 ; 0,41] |
| Attention linéaire | 34,6 s | 10,7 s | 0,29 [0,25 ; 0,34] |
| Expert partagé | 18,7 s | 4,7 s | 0,25 [0,23 ; 0,26] |
| Génération | 7,5 s | 7,2 s | 0,91 [0,79 ; 1,16] |

Les deux bras de ces paires quantifiaient le latent une seule fois par token, un essai de #312 qui n'a pas été retenu. Les bits
du chemin AVX2 ont aussi été vérifiés sur ce Mac, sous Rosetta ; ses temps, émulés, ne disent rien d'un processeur x86.
