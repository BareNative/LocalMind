# 0075. Lire les morceaux de prompt sur Vulkan par des tuiles qui gardent l'ordre des sommes

- **Statut** : proposée
- **Date** : 2026-12-23
- **Tickets et PR liés** : #309, #345

## Contexte

Un morceau de prompt envoie jusqu'à 32 jetons à la même matrice. Le programme d'un morceau enregistrait un `matvec` par jeton : chaque
matrice était relue 32 fois.

Une première version lisait les morceaux par `VK_KHR_cooperative_matrix` (tuiles FP16 de 16 × 16 × 16, sommes en FP32). Sur une
Radeon 8060S, le prompt de Nano passait de 15,6 à 25,9 jetons/s. Mais l'ordre des sommes y appartient au pilote : un jeton n'avait pas
les mêmes bits seul et dans un morceau, et le texte généré changeait d'un mot. L'ADR 0073 a refusé cela sur Metal, où MLX a été écarté
parce qu'une réponse aurait dépendu du découpage de son prompt.

Temps d'un produit de 9216 × 3072 sur une Radeon AI PRO R9700 (RADV, Mesa 26.2.4), le meilleur de cinq séries de cent :

| Jetons | FP8, un produit par jeton | FP8, tuiles | BF16, un produit par jeton | BF16, tuiles |
|---:|---:|---:|---:|---:|
| 8 | 0,99 ms | 0,78 ms | 1,38 ms | 0,83 ms |
| 16 | 1,90 ms | 0,84 ms | 2,50 ms | 0,87 ms |
| 32 | 3,89 ms | 0,88 ms | 4,83 ms | 0,93 ms |

Sur le même produit FP8 à 32 jetons, les matrices coopératives ont pris de 0,66 à 1,03 ms d'une série à l'autre.

## Décision

Nous ajoutons un pas `Program::matmat` : le produit d'une matrice par les jetons d'un morceau, avec un pas entre les entrées et entre
les sorties des jetons, et une zone où ranger les entrées. Il rend, pour chaque jeton, **les bits de `matvec`**. Les projections des
deux attentions et le feed-forward dense l'enregistrent.

- **Sur Vulkan**, à partir de 8 jetons, `matmat_bf16.comp` et `matmat_fp8.comp` lisent et décodent deux lignes une fois pour 32 jetons.
  Chaque invocation garde la tranche de colonnes, les paires, l'expression et l'ordre du shader `matvec` du même format.
- **Les entrées sont d'abord entrelacées** par `weave_tokens.comp` : colonne après colonne, les 32 jetons d'une colonne côte à côte.
  Une invocation suit alors deux flux de mémoire, comme pour un seul jeton.
- **En dessous de 8 jetons**, ou sans zone pour les entrées, c'est un produit par jeton.
- **Sur HIP et Metal**, des jetons qui se suivent vont aux tuiles de l'ADR 0073 quand le contexte les a, les autres à un produit par jeton.
- `Device::productTiles()` dit si le périphérique lit les poids une fois pour plusieurs jetons. `LOCALMIND_NO_TILES=1` désactive les
  tuiles de Vulkan, pour comparer des vitesses : les résultats ne changent pas.

## Alternatives écartées

- **Matrices coopératives.** Aussi rapides ou un peu plus (voir le contexte), mais avec un autre ordre des sommes, des entrées réduites
  à 22 bits et une extension que lavapipe n'offre pas sous cette forme : la CI n'exécutait pas ces shaders. Un scénario du moteur
  échouait sur la Radeon 8060S sous Windows sans que la cause soit établie, et Mesa annulait la moitié basse des entrées.
- **Ordre gardé, entrées lues jeton après jeton.** 16,5 ms à 32 jetons sur la R9700 au lieu de 0,98 : une invocation suit alors 33 flux
  de mémoire. C'est ce que l'ADR 0010 avait trouvé à quatre vecteurs (329 ms contre 288).
- **Plus de lignes par groupe.** 2, 4 ou 8 lignes pour 32 jetons donnent le même temps ; deux tiennent dans les 16 Kio de mémoire
  partagée que tout périphérique Vulkan garantit.
- **Moins de 32 jetons par groupe.** Le temps d'une passe dépend peu du nombre de jetons du groupe : à 4 jetons par groupe, 32 jetons
  prennent 5,3 ms, plus qu'un produit par jeton.

## Conséquences

Un jeton a les mêmes bits seul, dans un morceau, et sur tout périphérique Vulkan : `tests/GpuStepTests.cpp` compare les octets du
pas `matmat` à ceux d'autant de `matvec`, et la CI le fait sur lavapipe, où elle vérifie que les tuiles ont tourné.

Ce que cela coûte :

- Un pas de plus par produit, qui recopie les entrées, et une zone de `32 × colonnes` flottants par groupe de 32 jetons dans la mémoire
  de travail. Le moteur réserve la plus large de chaque sous-couche.
- Les shaders `matvec_*` et `matmat_*` d'un même format se modifient ensemble.
- Une tuile calcule 32 sommes quel que soit le nombre de jetons : la vérification de quelques jetons prédits n'y gagne rien.

Ce qui n'est pas mesuré : le prompt entier de Nano avec ces tuiles, et la Radeon 8060S, dont la mémoire est partagée avec le
processeur. Si le prompt y retombe nettement sous 25,9 jetons/s, le compromis entre vitesse et mêmes bits est à reprendre avec ce
chiffre.
