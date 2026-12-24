# 0081. Lire les poids des produits Vulkan par blocs de 16 octets

- **Statut** : proposée
- **Date** : 2026-12-23
- **Tickets et PR liés** : #306, #305 ; complète l'ADR 0075

## Contexte

Les noyaux de la référence lisent les poids par vecteurs de 16 octets. Nos shaders lisaient des mots de 4 octets, et refaisaient à chaque mot le
calcul de sa place, la lecture de l'échelle et un test de fin. Sur les cartes AMD dédiées, un groupe de travail calcule une ligne et ses
invocations prennent les colonnes à tour de rôle (ADR 0075) : la taille de ce qu'elles prennent est donc libre, au prix d'un autre ordre des sommes.

## Décision

En dessous de 64 lignes par groupe, une invocation prend **16 octets de codes à la fois** : 16 poids FP8 ou un groupe de 32 poids MXFP4 ; en BF16, deux
blocs, soit 16 poids. L'échelle d'un groupe est lue une fois. Les produits des experts passent eux aussi au tour de rôle.

À 64 lignes, rien ne change, pas même les bits : aucune de ces cartes n'a été mesurée.

Mesures dans `docs/inference/blocs.md`.

## Alternatives écartées

- **Le tour de rôle par blocs à 64 lignes** : c'est l'arithmétique de cartes que nous n'avons pas.
- **Lire par `uvec4` sans changer le partage des colonnes** : un tour ne donnait à chaque invocation que 4 octets en BF16 et 2 en FP8, moins qu'un bloc.
- **Une extension d'adressage par pointeurs** : une demande de plus au pilote, alors qu'une seconde déclaration du même tampon suffit.

## Conséquences

Les derniers bits des produits changent sur les cartes AMD dédiées. L'écart avec le processeur reste dans la tolérance des tests, et FP8 donne toujours les bits de BF16
sur les mêmes poids.

Un shader qui veut donner les mêmes bits que ces produits, pour plusieurs vecteurs par exemple, doit prendre les colonnes dans le même ordre.
