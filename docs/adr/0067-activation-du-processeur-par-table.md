# 0067. Lire aussi sur le processeur l'activation dans une table

- **Statut** : proposée
- **Date** : 2026-12-22
- **Tickets et PR liés** : #312

## Contexte

L'activation des feed-forwards, `relu(c · tanh(x / c))²` arrondie en BF16, appelait `std::tanh` pour chaque valeur cachée de
chaque expert : 4 096 appels par expert, dix experts par token et par couche. Les cartes, elles, la lisent dans une table que le
noyau du processeur calcule ([ADR 0020](0020-activation-gpu-par-table.md)). L'entrée est toujours une valeur BF16.

## Décision

Le moteur **lit l'activation dans une table** de 32 768 valeurs BF16 (64 Kio), calculée au chargement par `clampedRelu2` pour les
motifs positifs ou nuls ; une entrée négative ou NaN donne zéro. La lecture arrondit elle-même l'entrée en BF16, ce qui remplace
la boucle d'arrondi qui la précédait.

`clampedRelu2` reste la définition : elle fait la table du processeur comme celles des cartes. Un scénario compare les deux, bit
pour bit, pour les 65 536 motifs BF16 et pour des flottants entre eux.

## Alternatives écartées

- **Un `tanh` vectorisé** : il aurait fallu prouver qu'il donne les bits de la bibliothèque C.
- **Une table de flottants** : deux fois plus de cache pour éviter un décalage.

## Conséquences

Aucune sortie ne change. Les valeurs lues sont celles de la bibliothèque C de la machine, comme avant.

## Mesures

Apple M2, Clang de Homebrew, scénario `Speed of the expert products` avec `LOCALMIND_TEST_TIMING=1`, un fil, meilleure de 40
passes : l'activation d'un expert, arrondi compris, passe de 16,3 à 2,5 µs, sur environ 240 µs pour l'expert entier (entiers, NEON).

**Dans le moteur, aucun gain n'est mesurable.** Même machine (16 Go), Mistral 5 Nano, `--cpu --mtp off --int8-experts
--expert-ram 1 --temperature 0`, un prompt de 93 tokens et 8 tokens générés, dix paires dans l'ordre alterné, chacune depuis un
dossier de données vide ; mêmes textes. Médiane des rapports après / avant et son intervalle à 95 % : experts routés 1,00
[0,91 ; 1,02], lecture du prompt 0,99 [0,83 ; 1,01]. La table est gardée pour le gain du noyau, et parce que processeur et
cartes suivent alors la même règle.
