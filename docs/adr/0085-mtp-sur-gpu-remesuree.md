# 0085. MTP sur GPU, remesurée : rien à reprendre du fork

- **Statut** : proposée
- **Date** : 2026-12-24
- **Tickets et PR liés** : #310, #305 ; complète les ADR 0009, 0025 et 0036

## Contexte

L'ADR 0036 fixe un seuil : une passe de deux tokens doit coûter moins de 1,5 token seul pour que la prédiction multi-tokens rapporte. Le fork vLLM de
Mistral 5 évite quatre coûts que nous payons, et #310 propose de les éviter aussi : la copie des états GDP, les retours à l'hôte entre deux profondeurs du
drafter, la tête des tokens refusés, et une sélection de l'indexeur par profondeur.

Mesures sur une Radeon AI PRO R9700 (RADV), avec tous les experts de la passe dans le cache de la carte :

| | Passe de 2 | 1 token seul | Rapport |
|---|---:|---:|---:|
| ADR 0036 | 145 ms | 61 ms | 2,4 |
| Aujourd'hui | 51 ms | 22 ms | 2,3 |

Une proposition du drafter coûte 4,9 ms, et 54 à 62 % des propositions sont acceptées sur le prompt mesuré. Le seuil devient donc
1,57 × 22 − 4,9 ≈ 30 ms, soit 1,35 token seul. De bout en bout, avec une proposition par passe, la génération tombe à 0,72 fois son débit sans
drafter [0,71 ; 0,73] (six paires alternées).

## Décision

**La décision de l'ADR 0036 tient : pas de drafter sur la carte par défaut.** Aucun des quatre coûts que le fork évite ne se voit ici, et le moteur
ne change pas.

## Alternatives écartées

- **Ne calculer la tête d'un token que s'il est jugé** : écrit, mesuré, retiré. Une proposition refusée coûte 2,8 ms de moins, mais la génération avec drafter ne va pas plus
  vite : 0,99 fois son débit [0,96 ; 1,02] (sept paires alternées).
- **Un emplacement d'état par token au lieu d'une copie** : la passe prend 51 ms avec les copies et 51 à 53 ms sans, et reprendre un token coûte 0,2 ms. Il n'y a rien à
  gagner, et la récurrence devrait lire et écrire à deux endroits.
- **Les profondeurs du drafter dans un seul programme**, et **la sélection de l'indexeur gardée d'une profondeur à l'autre** : quand la carte ne tient pas tous les experts, le
  moteur ne fait qu'une proposition par passe (ADR 0025). Il n'y a donc pas de seconde profondeur. À reprendre pour une carte qui les tient tous.

## Conséquences

- Le scénario de la passe charge le drafter et imprime aussi ce que coûte une proposition : le seuil se recalcule sans autre outil.
- Un scénario vérifie, sur chaque carte, que les tokens jugés dans une passe par couches sont ceux de la génération simple, que la proposition soit acceptée ou refusée.
- Ce qui sépare la passe du seuil est dans ses produits. Les experts routés y prennent 18 ms contre 6 pour un token seul, parce que chaque token y est soumis et attendu
  à part ; l'attention linéaire, 17 contre 8. Même ramenés à deux tokens seuls, ils laisseraient la passe au-dessus de 40 ms.
- La copie des états par l'hôte, quand la passe dépasse les emplacements réservés, n'est pas mesurée.
