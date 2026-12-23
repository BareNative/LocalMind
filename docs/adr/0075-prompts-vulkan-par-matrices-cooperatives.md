# 0075. Lire les morceaux de prompt sur Vulkan par des matrices coopératives, à une tolérance près

- **Statut** : proposée
- **Date** : 2026-12-23
- **Tickets et PR liés** : #309, #345

## Contexte

Un morceau de prompt envoie jusqu'à 32 jetons à la même matrice. Le programme d'un morceau enregistrait un `matvec` par jeton : chaque
matrice était relue 32 fois. `VK_KHR_cooperative_matrix` donne des produits de tuiles 16 × 16 × 16 en FP16, sommés en FP32.

Mesures, tuiles contre un produit par jeton :

| Machine | Cas | Par jeton | Tuiles |
|---|---|---:|---:|
| Radeon 8060S, Windows, pilote 26.12.1 | Nano, prompt de 419 jetons | 15,6 jetons/s | 25,9 jetons/s |
| Radeon 8060S, même course | Nano, 20 jetons générés | 13,53 jetons/s | 13,49 jetons/s |
| Radeon AI PRO R9700, RADV, Mesa 26.2.4 | Un produit FP8 de 9216 × 3072 par 32 jetons | 3,8 ms | 0,91 à 1,03 ms |

Trois faits contraignent la décision :

- L'ordre des sommes d'un produit de matrices coopératives appartient au pilote. Un jeton n'a donc pas les mêmes bits seul et dans un
  morceau, quel que soit le soin mis ailleurs.
- Le FP16 porte 11 bits et s'arrête à 65504. Les poids BF16 (8 bits) et FP8 (4 bits) y tiennent exactement ; une entrée, qui est un
  flottant quelconque, non.
- L'ADR 0073 a fait le choix inverse sur Metal : ses tuiles gardent les termes et l'ordre du produit seul, et MLX y a été écarté parce
  qu'une réponse aurait dépendu du découpage de son prompt.

## Décision

Nous ajoutons un pas `Program::matmat` : le produit d'une matrice par les jetons d'un morceau, avec un pas entre les entrées et entre
les sorties des jetons. Les projections des deux attentions et le feed-forward dense l'enregistrent.

- **Sur Vulkan**, quand le pilote a la tuile 16 × 16 × 16 (FP16, sommes FP32, portée du sous-groupe), des sous-groupes de 32 ou 64,
  256 invocations par groupe et 26 Kio de mémoire partagée, `matmat_bf16.comp` et `matmat_fp8.comp` lisent 64 lignes une fois pour 32
  jetons. Sinon, et pour un seul jeton, une largeur qui n'est pas multiple de 64 ou un format de GGUF, c'est un produit par jeton.
- **Les poids** sont multipliés par une puissance de deux par matrice, calculée au chargement, qui les amène sous 2^15.
- **Les entrées** sont multipliées par une puissance de deux par jeton, calculée dans le shader, puis coupées en deux moitiés FP16 : il en
  reste environ 22 bits sur 24. La coupe se fait dans les bits du flottant.
- **Le résultat** se compare à celui du processeur à une tolérance (1e-5 dans `tests/GpuStepTests.cpp`), jamais bit pour bit.
  `Device::productTiles()` dit si le périphérique prend ce chemin.
- **Sur HIP et Metal**, `matmat` garde les bits de `matvec` : des jetons qui se suivent vont aux tuiles de l'ADR 0073 quand le contexte
  les a, les autres à un produit par jeton.
- `LOCALMIND_NO_TILES=1` désactive les tuiles de Vulkan, pour comparer.

Cette décision accepte qu'une réponse dépende, sur Vulkan, du découpage de son prompt : c'est le point qui reste à trancher avant de
l'accepter, puisque l'ADR 0073 l'a refusé sur Metal.

## Alternatives écartées

- **Tuiles en BF16 seulement, un produit par jeton en FP8.** Les tuiles BF16 changent l'ordre des sommes elles aussi, et le tronc de
  Mistral 5 est surtout en FP8 : le gain mesuré disparaîtrait presque entier sans rendre les bits.
- **Tuiles classiques qui gardent l'ordre des sommes, comme sur Metal.** C'est la seule voie qui rend les mêmes bits seul et en
  morceau. Elle n'a pas été mesurée sur Vulkan ; sur un Apple M2 elle gagne un facteur dix sur un produit par jeton (ADR 0073).
- **Entrées converties en FP16 sans échelle.** Au-delà de 65504 une entrée devient infinie et la ligne entière vaut NaN ; sous 2^-25
  elle disparaît.
- **Moitié basse calculée par `v - float(float16_t(v))`.** Mesa prend l'aller-retour pour la valeur elle-même et la moitié basse vaut
  zéro : l'erreur relative monte à 2e-4 sur RADV. Les entrées des tests étaient arrondies en BF16 et ne le montraient pas.
- **Tailles des tuiles par constantes de spécialisation.** Le pilote 26.12.1 de la Radeon 8060S s'arrête quand la taille d'une matrice
  coopérative ou d'un tableau partagé en vient.

## Conséquences

Le prompt se lit 1,7 fois plus vite sur la Radeon 8060S ; la génération ne change pas. L'échelle par jeton coûte environ 10 % du temps
d'un produit sur la R9700 (0,83 à 0,90 ms sans elle).

Ce que cela coûte :

- Sur un périphérique à tuiles, un jeton lu dans un morceau et le même jeton lu seul diffèrent dans les derniers bits. Sur Nano, le
  texte généré après un prompt de 419 jetons change d'un mot à la première ligne.
- « The mixers on the GPU read tokens as the CPU engine does » échoue sur la Radeon 8060S sous Windows (4,68e-2 pour un seuil de 1e-3,
  conversation plus longue que le cache du périphérique, lue par morceaux) et passe sur la R9700 sous RADV (1,6e-7). L'explication
  avancée, des ex æquo du top-K de l'indexeur qui basculent, n'est pas démontrée : il reste à comparer les positions retenues avec et
  sans `LOCALMIND_NO_TILES` sur cette machine.
- La CI n'exécute pas ces shaders : lavapipe a des sous-groupes de 8 et les runners n'ont pas de carte. Le scénario des produits de
  plusieurs jetons y vérifie le chemin par jeton ; il n'a couru sur les tuiles que là où il affiche « GPU tiles on ».
- Au chargement, les poids BF16 des matrices dont la largeur est multiple de 64 sont parcourus une fois pour trouver leur plus grand
  exposant.

À revoir si la décision devient « mêmes bits seul et en morceau » : il faudra des tuiles classiques, et `productTiles()` disparaît.
