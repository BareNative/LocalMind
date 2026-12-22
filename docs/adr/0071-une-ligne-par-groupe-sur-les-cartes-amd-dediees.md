# 0071. Une ligne par groupe de travail sur les cartes AMD dédiées, 64 ailleurs

- **Statut** : proposée
- **Date** : 2026-12-23
- **Tickets et PR liés** : #332, #333, #35 ; revient sur une alternative écartée par l'ADR 0036, complète l'ADR 0070

## Contexte

Les shaders calculaient 64 lignes d'une matrice par groupe de travail, réglage choisi pour une puce intégrée (#35). Une matrice de
768 lignes n'y remplit que 12 groupes. L'ADR 0036 avait essayé 1, 4 et 8 lignes sans changer l'ordre des sommes, et mesuré une
perte de près de moitié ; l'essai refait donne la même chose sur un modèle dense.

En faisant aussi prendre les colonnes à tour de rôle par les invocations, le sens s'inverse. Une ligne contre 64, dix paires, Radeon AI
PRO R9700 (`docs/inference/lignes.md`) : l'écart médian entre jetons est multiplié par 0,48 sur Ministral 8B et par 0,66 sur
Mistral 5 Nano, sans qu'un garde-fou soit franchi.

## Décision

Vulkan calcule une ligne par groupe sur les cartes AMD dédiées, et 64 sur toutes les autres. Avec moins de 64 lignes, les produits
BF16 et FP8 prennent les colonnes à tour de rôle. `--rows-per-group` impose un nombre, et la recherche automatique essaie 1 et 64.

Nous l'adoptons pour Mistral 5 Nano bien que le protocole n'y dise que `inconclusive`. Il ne peut pas y dire `adopt` : la configuration
d'origine n'écrit déjà pas deux fois les mêmes jetons. Les deux autres conditions, l'effet et les garde-fous, sont remplies, et
les produits sont comparés à ceux du processeur dans les tests.

## Alternatives écartées

- **Une ligne partout** : aucune puce intégrée n'a été mesurée, et c'est pour elles que 64 a été choisi.
- **Une ligne pour toute carte dédiée** : rien n'a été mesuré chez NVIDIA ni chez Intel. Le réglage et la recherche automatique
  permettent de l'essayer.
- **Une ligne pour RDNA 4 seule** : Vulkan ne donne pas la famille de façon portable, et le backend HIP prend déjà une ligne
  pour toutes. Le risque est une perte sur une famille plus ancienne, que `--rows-per-group 64` annule.
- **Moins de lignes en gardant l'ordre des sommes**, donc les bits : près de trois fois plus lent sur le modèle dense.
- **Le nouvel ordre à 64 lignes** : plus lent que l'ancien sur le modèle dense.

## Conséquences

Les derniers bits d'un produit dépendent du nombre de lignes, donc de la carte : une réponse gloutonne peut différer entre deux machines, ce
que faisait déjà le passage du processeur à la carte.

La comparaison qui fondait l'ADR 0070 change. Contre ce Vulkan, HIP ne remet plus que 5 % de jetons en plus sur Ministral 8B, et
en remet 9 % de moins sur Mistral 5 Nano (`docs/inference/hip.md`). Sa décision, Vulkan par défaut, en sort renforcée.

À revoir quand une puce intégrée ou une carte d'une autre marque aura été mesurée.
