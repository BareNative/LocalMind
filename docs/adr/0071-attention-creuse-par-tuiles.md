# 0071. Calculer l'attention creuse du processeur par tuiles du cache, toutes les têtes ensemble

- **Statut** : proposée
- **Date** : 2026-12-22
- **Tickets et PR liés** : #311

## Contexte

Sur le processeur, l'attention creuse relisait son cache une tête à la fois : au-delà de `dsa.topk` positions, l'indexeur décodait
chaque clé par une table puis faisait un produit par tête ; les clés et les valeurs choisies étaient décodées par un seul fil, puis
chacune des seize têtes parcourait les 2 048 clés. Le coût de l'indexeur grandit avec le contexte.

Le produit `dot` ajoute ses termes dans un ordre fixé ([ADR 0004](0004-chemin-de-reference-et-egalite-binaire.md)). Sans AVX2,
c'est une seule chaîne d'additions, que seuls plusieurs produits menés ensemble peuvent accélérer, comme pour les lignes du tronc
([ADR 0068](0068-decoder-une-fois-les-lignes-du-tronc.md)).

## Décision

- Les lignes du cache sont lues **par tuiles de seize**, décodées une fois, et appliquées à quatre têtes à la fois. L'indexeur et
  l'attention partagent ce noyau ; le décodage se fait dans les fils qui calculent.
- Chaque somme garde l'ordre de `dot`, mais l'attention creuse a son propre produit, `dotApart` : hors des registres AVX2, il
  arrondit la multiplication avant l'addition. Écrire les deux dans deux instructions suffit à Clang, pas à GCC, qui les fusionne
  quand même : la définition et les tuiles sont donc dans une seule unité, `KernelsAttention.cpp`, compilée avec
  `-ffp-contract=off`. `dot` laisse ce choix au compilateur ; la vision, le mélangeur et le moteur dense s'en servent et ne
  changent pas.
- Le décodage E4M3 est écrit sans table, donc vectorisé par le compilateur.
- `indexerScoresPlain` et `attendHead` restent la définition. Un scénario compare les deux bit pour bit, en FP8 et en BF16,
  jusqu'à des échelles dont les produits sont sous-normaux.

## Alternatives écartées

Les trois premières viennent du fork de référence (#311).

- **Noter l'indexeur sur les codes, l'échelle de la clé appliquée une fois à la fin** : exact pour une puissance de deux, sauf quand
  un intermédiaire est sous-normal, ce qui demande des bornes sur les requêtes, les poids et les échelles. Essayé : 463 µs contre
  497 à 32 768 positions et 164 contre 170 à 8 192, moins que l'écart entre deux courses.
- **Garder une copie décodée du cache sous `dsa.topk` positions**, ou la décoder une fois par lot du prompt : décoder les 2 048
  clés et valeurs prend 274 µs sur un fil, donc une quarantaine de microsecondes réparties sur huit, sur environ 400 pour les
  têtes ; la copie prendrait 4 Mio par couche.
- **Ranger côte à côte clés, valeurs et échelles d'une position** : l'attention prend le même temps que les 2 048 positions soient
  les seules du cache ou choisies parmi 32 768 (358 et 361 µs). Elle n'est pas limitée par la disposition du cache.
- **La pagination, les têtes complétées à 32 et le softmax en base 2 du fork** : le ticket les écarte, le dernier parce qu'il change
  l'ordre des sommes.

## Conséquences

Mistral 5 Nano ne change pas : aux largeurs de son attention (128 et 256), `dotApart` a rendu les bits de `dot` sur le M2 et, sous
Rosetta, par le chemin AVX2, et l'attention entière ceux de `develop` à 2 048, 8 192 et 32 768 positions. À d'autres
largeurs, les derniers bits peuvent différer là où le compilateur fusionnait. L'attention calculée sur la carte n'est
pas concernée.

## Mesures

Apple M2, huit fils, Clang de Homebrew, `LOCALMIND_TEST_TIMING=1`.

**Dans le moteur**, scénario `Time of the sparse attention of the engine as the context grows` : un modèle synthétique dont
l'attention a les dimensions de Mistral 5 Nano (16 têtes de 256, 4 têtes d'indexeur de 128, `dsa.topk` de 2 048) et dont le reste
est minuscule. µs par token et par couche d'attention creuse, moyenne de 64 tokens ; aucune sélection fautive :

| Positions | Avant | Après |
| --- | --- | --- |
| 2 048 | 2 132 | 755 |
| 8 192 | 2 662 | 962 |
| 32 768 | 4 328 | 1 515 |

Mistral 5 Nano a huit couches d'attention creuse. Le vrai modèle n'a pas été mené à ces longueurs : lire 32 768 tokens lui prend
plus de deux heures sur cette machine, presque toutes passées hors de l'attention creuse.
