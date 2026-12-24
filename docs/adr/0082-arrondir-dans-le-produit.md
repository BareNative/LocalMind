# 0082. Arrondir en BF16 dans le produit

- **Statut** : proposée
- **Date** : 2026-12-23
- **Tickets et PR liés** : #307, #305 ; complète les ADR 0018 et 0052

## Contexte

Le modèle arrondit en BF16 le résultat de presque chaque produit. Dans un programme de la carte, cet arrondi était une étape à part : une barrière qui
attend le produit, puis un lancement qui relit et réécrit chaque valeur. Le shader des experts routés l'avait déjà dans son produit, le tronc non.

## Décision

- **Un produit d'un programme peut arrondir ses résultats** (`Program::matvec(…, rounded)`). Le résultat est celui de l'étape `roundBf16` qui suivrait,
  au bit près. Un scénario le vérifie sur chaque périphérique et pour chaque format de matrice, et vérifie qu'une étape est épargnée.
- L'étape `roundBf16` reste, pour les valeurs qui ne sortent pas d'un produit.
- **Le segment d'un programme distingue** les deux sortes de produits : un plan ne peut pas être pris pour l'autre.

Par jeton de Mistral 5 Nano, sur une Radeon AI PRO R9700 (RADV), 6 500 experts dans le cache de la carte, les mêmes jetons des deux côtés :

| | Étape à part | Dans le produit |
|---|---:|---:|
| Lancements | 4 387 | 3 964 |
| Barrières | 1 974 | 1 697 |
| Génération, deux courses alternées (jetons/s) | 28,6 et 29,1 | 30,0 et 29,8 |

Le périphérique compte lui-même ses lancements et ses barrières ; `--benchmark` les rapporte sous `device`.

## Alternatives écartées

- **Empiler les six projections en une seule matrice sur la carte** : elles n'attendent déjà rien les unes des autres, donc aucune barrière ne serait gagnée,
  seulement cinq lancements. Il faudrait en échange une matrice de plus à charger, alors que leurs formats peuvent différer.
- **Calculer sur le processeur les six projections d'un mélangeur en une seule région parallèle**, au lieu de six : écrit et retiré. L'attention linéaire
  prend de 77,6 à 81,3 ms par jeton avec six régions, de 79,8 à 81,2 avec une seule, sur un Ryzen 9 3900X.
- **Arrondir toujours dans le produit** : un produit du chemin par couches rend des résultats non arrondis à l'hôte, qui les arrondit.

## Conséquences

Chaque noyau de produit porte un mode de plus, sur Vulkan, HIP, CUDA et Metal. Un nouveau noyau de produit doit l'avoir.
