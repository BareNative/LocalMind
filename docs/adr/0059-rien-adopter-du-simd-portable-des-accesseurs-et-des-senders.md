# 0059. N'adopter ni le SIMD portable, ni les accesseurs de C++26, ni les senders

- **Statut** : proposée
- **Date** : 2026-12-22
- **Tickets et PR liés** : #207

## Contexte

L'[ADR 0056](0056-garder-les-allocations-et-le-niveau-c23-du-chemin-processeur.md) notait ce que la bibliothèque standard de GCC
offrait, sans rien essayer. #207 demande des prototypes isolés : un SIMD portable pour les blocs GGUF et les blocs d'experts
quantifiés sur x86 et ARM, comparé au scalaire et à AVX2, les accesseurs alignés et les dispositions paddées, et les adaptateurs
sender/receiver contre les tickets de `lm.execution`, coût d'ordonnancement et annulation.

Ces prototypes sont dans `tools/experiments`, un projet CMake à part qui compile les vrais modules `lm.kernels` et
`lm.execution`. Il n'ajoute aucune dépendance au produit (stdexec est celui que WebFront télécharge déjà) et aucun type
expérimental n'atteint la façade. La CI le construit et le lance ; une variante qui donne d'autres bits la fait échouer.

## Décision

Nous n'adoptons rien. LocalMind reste en C++23, avec ses chemins écrits par jeu d'instructions.

## Ce qui est offert

| | GCC 16 (Linux, macOS) | Clang 23 (Homebrew) | MSVC (CI) |
| --- | --- | --- | --- |
| `std::simd` | non | non | non |
| `std::experimental::simd` | oui | en-tête sans `fma` | non |
| `std::aligned_accessor` | en C++26 | en C++26 | non |
| Dispositions paddées | en C++26 | non | non |
| `std::execution` | non | non | non |

GCC 16.2 s'arrête sur une erreur interne en compilant stdexec à côté d'un module importé : les senders ne sont mesurés qu'avec
Clang.

## Mesures

**SIMD portable.** Une matrice de 4 096 × 768 sur un fil, meilleure de 40 passes, `-march=native`, GCC 16. Les activations et
les poids commencent un élément après le début de leur tampon. Le prototype donne les bits des noyaux ; pour Q8_0, une
dernière partie de vecteur est masquée, vérifiée sur des lignes de 1 à 80 colonnes.

| Produit | Apple M2 | Xeon Platinum 8573C (CI) |
| --- | --- | --- |
| Q8_0, C++ simple | 590 à 694 µs | 1 020 µs |
| Q8_0, NEON ou AVX2 | 563 µs | 581 µs (AVX-512 : 593 µs) |
| Q8_0, `std::experimental::simd` | 1 272 à 1 308 µs | 3 266 µs |
| MXFP4, NEON ou AVX2 | 287 µs | 286 µs |
| MXFP4, `std::experimental::simd` | 593 µs | 1 013 µs |

L'en-tête n'a ni permutation d'octets ni lecture dans une table par vecteur : les codes MXFP4 se décodent un par un. Seuls Q8_0
et MXFP4 ont un prototype, pas Q6_K ni Q4_K, dont les codes demandent les mêmes opérations.

**Accesseurs et dispositions.** Un produit matrice-vecteur en C++ simple à travers un `std::mdspan` paddé et aligné va à la
vitesse des pointeurs bruts, à 0,3 % près (M2 et Xeon), avec les mêmes bits. L'alignement est une précondition de
`aligned_accessor` : il ne convient qu'à un tampon vérifié à l'exécution, pas aux blocs d'un GGUF, qui commencent où finit son
en-tête.

**Senders et tickets.** Apple M2, Clang 23, meilleure de 40 séries de 1 000, trois exécutions, sur un pilote simulé qui finit
le travail dès qu'on le lui demande.

| Par soumission, attente comprise | Temps |
| --- | --- |
| Ticket de `lm.execution` | 51 à 53 ns |
| Chaîne de senders exécutée sur place | 27 à 29 ns |
| Chaîne de senders par un thread d'un pool | 0,5 à 1,8 µs |

Annulation : un ticket annulé pendant que son travail tourne est vidé, puis rend `cancelled` ; un sender dont l'arrêt est
demandé avant qu'il démarre ne s'exécute pas. Les deux ne rendent pas le même service : le ticket garde les allocations que le
travail touche jusqu'à ce que le périphérique ait fini, ce qu'une chaîne de senders ne fait pas seule.

## Alternatives écartées

- **Adopter `std::experimental::simd`** : deux à six fois plus lent que les chemins existants, et absent de deux des trois
  compilateurs.
- **Extensions vectorielles du compilateur** : le projet n'en admet pas (`CMAKE_CXX_EXTENSIONS OFF`).
- **Remplacer les tickets par des senders** : 25 ns de gagnées par soumission, quand une soumission à une carte coûte des
  microsecondes, au prix d'une dépendance et de la rétention à réécrire.

## Conséquences

Un nouveau jeu d'instructions demande toujours son propre chemin. Ces prototypes sont à relancer quand un des trois
compilateurs offrira `std::simd` ou `std::execution`.
