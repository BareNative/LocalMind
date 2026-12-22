# 0057. Calculer le produit MXFP4 en NEON dans l'ordre d'addition d'AVX2

- **Statut** : proposée
- **Date** : 2026-12-22
- **Tickets et PR liés** : #207

## Contexte

Le produit flottant des experts routés (MXFP4) n'avait qu'un chemin AVX2 et le C++ simple ; sur ARM, c'est le C++ simple qui
calculait les experts absents du cache du GPU ([ADR 0056](0056-garder-les-allocations-et-le-niveau-c23-du-chemin-processeur.md)
le laissait ouvert, faute de machine ARM). Sur un Apple M2, un expert (768 × 4 096 puis 4 096 × 768, poids aléatoires) sur un
fil y prend 2 193 µs, contre 236 µs au chemin entier NEON.

Le C++ simple additionne les 32 poids d'un groupe l'un après l'autre : cette suite d'additions flottantes ne se vectorise pas
sans changer l'ordre. Un chemin NEON plus rapide ne peut donc pas donner ses bits.

## Décision

Sur les processeurs ARM 64 bits, `matvecMxfp4` et `matmulMxfp4` utilisent NEON **dans l'ordre du chemin AVX2** : huit voies,
chacune sommant les quatre poids distants de 8 d'un groupe (premier produit arrondi, les autres fusionnés), puis une
multiplication fusionnée par l'échelle du groupe dans l'un de huit accumulateurs. Les deux chemins vectoriels donnent les mêmes
bits ; un scénario compare celui de la machine à cet ordre écrit en C++ simple, à des adresses non alignées.

NEON fait partie de tout processeur ARM 64 bits : le choix se fait à la compilation. La référence reste le processeur, un jeton
à la fois ; son arithmétique change sur ARM, comme elle diffère déjà sur x86 selon que la compilation a AVX2 ou non.

## Alternatives écartées

- **Vectoriser le seul décodage** pour garder l'ordre du C++ simple : la chaîne de 32 additions par groupe, qui limite le
  débit, resterait.
- **SIMD portable** (`std::simd`) : les compilateurs de la CI ne l'offrent pas au niveau exigé
  ([ADR 0056](0056-garder-les-allocations-et-le-niveau-c23-du-chemin-processeur.md)).
- **Choisir le chemin à l'exécution**, comme pour W4A8 : NEON n'est pas optionnel sur ARM 64 bits.

## Conséquences

Sur ARM, les sorties flottantes diffèrent des versions précédentes dans les derniers bits des experts. Elles deviennent égales à
celles d'un processeur x86 avec AVX2 pour ce produit, pas pour le tronc, dont le produit reste en C++ simple sur ARM.

## Mesures

Apple M2 (4 cœurs rapides et 4 économes), Clang de Homebrew, scénario `Speed of the expert products` avec
`LOCALMIND_TEST_TIMING=1`, un expert sur un fil, meilleure de 40 passes.

| Chemin | Temps |
| --- | --- |
| Flottant, C++ simple (avant) | 2 193 µs |
| Flottant, NEON | 579 µs |
| Entier, NEON avec produits scalaires (W4A8) | 236 µs |
