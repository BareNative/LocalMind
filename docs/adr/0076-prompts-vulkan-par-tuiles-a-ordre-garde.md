# 0076. Lire les morceaux de prompt sur Vulkan par des tuiles qui gardent l'ordre des sommes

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

Temps d'un produit de 9216 × 3072 sur une Radeon AI PRO R9700 (RADV, Mesa 26.2.4), le meilleur de cinq séries de cent. L'ADR 0075
y fait calculer une ligne par groupe de travail, ce qui a rendu le produit par jeton deux à cinq fois plus rapide ; 64 lignes reste
le réglage des autres cartes.

| Lignes par groupe | Jetons | FP8, un produit par jeton | FP8, tuiles | BF16, un produit par jeton | BF16, tuiles |
|---:|---:|---:|---:|---:|---:|
| 64 | 8 | 0,97 ms | 0,76 ms | 1,38 ms | 0,81 ms |
| 64 | 16 | 1,88 ms | 0,83 ms | 2,51 ms | 0,87 ms |
| 64 | 32 | 3,91 ms | 0,87 ms | 4,90 ms | 0,94 ms |
| 1 | 8 | 0,40 ms | 0,68 ms | 0,27 ms | 0,68 ms |
| 1 | 16 | 0,77 ms | 0,70 ms | 0,53 ms | 0,70 ms |
| 1 | 32 | 1,54 ms | 0,73 ms | 0,89 ms | 0,73 ms |

Sur le produit FP8 à 32 jetons et 64 lignes, les matrices coopératives ont pris de 0,66 à 1,03 ms d'une série à l'autre.

Sur la Radeon 8060S (Windows, pilote 26.12.1), une puce intégrée, les mêmes tuiles se comportent autrement (#345). Nano, prompt de
419 jetons, 20 jetons générés :

| Lignes par groupe | Tuiles | Prompt | Génération |
|---:|---|---:|---:|
| 64 | non | 15,7 jetons/s | 13,48 jetons/s |
| 64 | oui | 22,5 jetons/s | 13,49 jetons/s |
| 1 | non | 25,6 jetons/s | 16,60 jetons/s |
| 1 | oui | 24,5 jetons/s | 16,42 jetons/s |

Les quatre textes sont les mêmes, octet pour octet. Une tuile y prend de 3,3 à 3,5 ms quel que soit son nombre de jetons, contre
moins de 1 ms sur la R9700. Elle n'y gagne qu'à partir de 14 jetons en BF16 et de 21 en FP8 avec 64 lignes par groupe ; avec une
ligne, à partir de 20 en BF16 et jamais en FP8.

## Décision

Nous ajoutons un pas `Program::matmat` : le produit d'une matrice par les jetons d'un morceau, avec un pas entre les entrées et entre
les sorties des jetons, et une zone où ranger les entrées. Il rend, pour chaque jeton, **les bits de `matvec`**. Les projections des
deux attentions et le feed-forward dense l'enregistrent.

- **Sur Vulkan**, `matmat_bf16.comp` et `matmat_fp8.comp` lisent et décodent deux lignes une fois pour 32 jetons. Chaque invocation
  garde les colonnes, les paires, l'expression et l'ordre du shader `matvec` du même format, pour l'un et l'autre de ses ordres :
  une plage de colonnes par invocation, ou seize poids à tour de rôle (ADR 0075 et 0081). La constante qui choisit l'ordre est
  celle de `matvec` (ADR 0083).
- **Le pas arrondit ses résultats en BF16 quand le programme le demande**, comme `matvec` (ADR 0082) : les tuiles le font dans le
  shader, sans pas de plus.
- **Le périphérique mesure à son ouverture le nombre de jetons à partir duquel une tuile gagne**, pour chaque format : il chronomètre
  des produits par jeton et des tuiles sur une matrice de la largeur du tronc (3072 colonnes, 48 Mio en BF16, 37 Mio en FP8),
  jusqu'à ce que trois séries de suite se tiennent à 5 %. Au-delà de 32 jetons, les tuiles de ce format ne servent pas.
  `Device::tilesFrom()` rend ces seuils.
- **Un rastériseur logiciel et un périphérique aux liaisons trop petites pour ces matrices gardent 8 jetons**, sans mesure.
- **Les entrées sont d'abord entrelacées** par `weave_tokens.comp` : colonne après colonne, les 32 jetons d'une colonne côte à côte.
  Une invocation suit alors deux flux de mémoire, comme pour un seul jeton.
- **En dessous de son seuil**, ou sans zone pour les entrées, c'est un produit par jeton.
- **Sur HIP et Metal**, des jetons qui se suivent vont aux tuiles de l'ADR 0073 quand le contexte les a, les autres à un produit par jeton.
- `Device::productTiles()` dit si le périphérique lit les poids une fois pour plusieurs jetons. `LOCALMIND_NO_TILES=1` désactive les
  tuiles de Vulkan et `LOCALMIND_TILES_FROM=<jetons>` impose leur seuil, pour comparer des vitesses : les résultats ne changent pas.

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
- **Des seuils constants.** Ceux tirés de la R9700 (8 jetons avec 64 lignes, 16 en FP8 et 28 en BF16 avec une) auraient rendu les
  produits FP8 de 16 à 32 jetons de 1,5 à 3,4 fois plus lents sur la 8060S à une ligne par groupe.
- **Une table de seuils par carte.** Deux cartes mesurées donnent quatre réponses différentes, et le réglage des lignes les déplace.

## Conséquences

Un jeton a les mêmes bits seul, dans un morceau, et sur tout périphérique Vulkan : `tests/GpuStepTests.cpp` compare les octets du
pas `matmat` à ceux d'autant de `matvec`, et la CI le fait sur lavapipe, où elle vérifie que les tuiles ont tourné.

Ce que cela coûte :

- Un pas de plus par produit, qui recopie les entrées, et une zone de `32 × colonnes` flottants par groupe de 32 jetons dans la mémoire
  de travail. Le moteur réserve la plus large de chaque sous-couche.
- Les shaders `matvec_*` et `matmat_*` d'un même format se modifient ensemble.
- Une tuile calcule 32 sommes quel que soit le nombre de jetons : la vérification de quelques jetons prédits n'y gagne rien.
- Sur une carte à une ligne par groupe, le gain est modeste : 2,1 fois sur un produit FP8 de 32 jetons sur la R9700, 1,2 fois en
  BF16 ; rien de mesurable sur la 8060S.
- L'ouverture d'un périphérique prend de 60 à 90 ms de plus sur la R9700 et de 150 à 290 ms sur la 8060S, où une tuile est quatre
  fois plus lente. Elle alloue 90 Mio le temps de la mesure.
- Près de 32 jetons, le seuil d'un format peut tomber d'un côté ou de l'autre d'une ouverture à la suivante (25 jetons ou jamais, en
  BF16 sur la R9700) : les deux chemins y prennent le même temps. La matrice mesurée n'a pas la taille de chacune de celles du modèle.

Les seuils que la 8060S se donne, sur trois ouvertures (#345) : 15 jetons en BF16 et 19 ou 20 en FP8 avec 64 lignes par groupe,
21 et jamais avec une ligne. Ils sont ceux que ses temps annonçaient. Nano y lit alors le même prompt de 419 jetons ainsi, une
course par réglage :

| Lignes par groupe | Tuiles | Prompt | Génération |
|---:|---|---:|---:|
| 64 | non | 15,5 jetons/s | 12,89 jetons/s |
| 64 | oui | 21,4 jetons/s | 13,44 jetons/s |
| 1 | non | 23,8 jetons/s | 16,45 jetons/s |
| 1 | oui | 24,4 jetons/s | 16,48 jetons/s |

Les quatre textes sont les mêmes, octet pour octet. Avec une ligne par groupe, les tuiles ne coûtent plus rien (24,4 contre 23,8
jetons/s, là où des seuils constants donnaient 24,5 contre 25,6) ; l'écart est dans le bruit d'une course.

Les temps de la R9700 du contexte datent d'avant l'ADR 0081, qui a rendu plus rapide le produit par jeton à une ligne par groupe.
Depuis, la R9700 se donne à une ligne des seuils de 12 à 22 jetons en BF16 et de 17 à 24 en FP8 selon l'ouverture, et toujours 7
ou 8 avec 64 lignes.

Sur la R9700, Nano lit un prompt de 440 jetons ainsi, par morceaux de 32 (médianes de six courses par réglage, tuiles et sans
tuiles alternées, 24 jetons générés) :

| Lignes par groupe | Tuiles | Prompt | Génération |
|---:|---|---:|---:|
| 64 | non | 22,4 jetons/s | 14,3 jetons/s |
| 64 | oui | 35,1 jetons/s | 14,6 jetons/s |
| 1 | non | 47,9 jetons/s | 22,6 jetons/s |
| 1 | oui | 46,9 jetons/s | 21,7 jetons/s |

Avec 64 lignes par groupe, les tuiles rendent le prompt 1,56 fois plus rapide, à chaque paire, et les douze textes sont les mêmes.
Avec une ligne, le réglage de cette carte, elles n'apportent rien : d'une paire à l'autre, de 6 % de moins à 7 % de plus, cinq
paires sur six contre elles, pendant que les débits des deux bras montaient de 45 à 51 jetons/s au fil de la série. Le seuil mesuré
à l'ouverture les y met pourtant en service : il compare un produit, pas un prompt. La génération se fait un jeton à la fois, hors
des tuiles : ses écarts sont le bruit de 24 jetons. À une ligne, deux textes sortent, dans un bras comme dans l'autre (ADR 0075).

Sur la 8060S, une ligne par groupe fait mieux que 64, avec ou sans tuiles, génération comprise (+23 %) : le choix des lignes par
groupe d'une puce AMD intégrée (ADR 0075) est à reprendre à part.
