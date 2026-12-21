# 0030. Calculer les produits des poids GGUF en flottants, avec l'activation intacte

- **Statut** : proposée
- **Date** : 2026-12-20
- **Tickets et PR liés** : #10, #145, #183

## Contexte

L'[ADR 0019](0019-lire-les-gguf-des-modeles-denses.md) fait lire à LocalMind les formats Q8_0, Q6_K et Q4_K. Les projets qui
écrivent ces fichiers les calculent en entiers : l'activation est quantifiée en int8 par blocs (Q8_K ou Q8_0), et chaque bloc de
poids se réduit par des produits scalaires entiers. C'est rapide, et cela change la réponse : la qualité d'un fichier quantifié
s'y mesure avec l'activation arrondie, ce que le fichier lui-même ne dit pas.

La règle du projet est de garder un chemin de référence et de lui comparer les autres, bit à bit quand l'arithmétique est la
même ([ADR 0004](0004-chemin-de-reference-et-egalite-binaire.md)). Le ticket #145 demande qu'un noyau quantifié corresponde au
produit flottant des poids qu'il déquantifie, et que le moteur corresponde au moteur BF16 chargé avec ces mêmes poids.

## Décision

Nous déquantifions chaque bloc en flottants, avec les formules des formats (celles de `ggml` : `d * q` pour Q8_0, `d * scale * q
- dmin * minimum` pour Q4_K, `d * scale * (q - 32)` pour Q6_K), puis nous réduisons la ligne contre l'activation en flottants,
dans seize accumulateurs fusionnés additionnés par un arbre fixe. L'activation n'est pas quantifiée.

- La déquantification donne les bits de la bibliothèque `gguf` de llama.cpp : les produits de deux nombres de quelques bits sont
  exacts en flottant, et le reste n'est arrondi qu'une fois. Elle est vérifiée sur des blocs écrits par cette bibliothèque
  (`tools/gen_gguf_reference.py`).
- Les chemins scalaire, AVX2, AVX-512 et NEON donnent les mêmes bits : ils ne diffèrent que par la façon de décoder et
  d'accumuler les seize voies.
- Le GPU additionne dans un autre ordre, comme pour les poids BF16 : ses produits sont proches, pas identiques.

## Alternatives écartées

- **Activation en int8, comme llama.cpp** : plus rapide sur le CPU, mais l'arithmétique n'est plus celle du produit flottant des
  poids, et il n'y aurait plus de référence à laquelle comparer le GPU. Une option pourra s'ajouter, comme les experts W4A8
  ([ADR 0016](0016-experts-entiers-w4a8.md)), si la mesure la justifie.
- **Déquantifier tout le fichier en BF16 au chargement** : la mémoire de la machine redevient celle du BF16, ce qui retire
  l'intérêt du fichier quantifié.

## Conséquences

Les modèles quantifiés s'exécutent avec le calcul le plus proche de ce que les poids déclarent, et les tests peuvent exiger
l'égalité binaire entre chemins. Le prix est la vitesse : le CPU lit les mêmes octets qu'un moteur entier, mais décode chaque
poids en flottant avant de le multiplier. Si la mesure montre que les produits entiers valent leur écart, une nouvelle ADR les
introduira à côté de celui-ci.
