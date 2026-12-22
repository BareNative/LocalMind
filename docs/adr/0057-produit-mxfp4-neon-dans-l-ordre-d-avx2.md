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

**Dans le moteur.** Même machine (16 Go), Mistral 5 Nano, `--run --mtp off --expert-ram 1 --temperature 0`, 24 tokens, un
prompt, dix paires avant / après dans l'ordre alterné, chacune depuis un dossier de données vide. Médianes, et médiane des
rapports après / avant avec son intervalle à 95 % (rééchantillonnage). En CPU seul (`--cpu`), puis en charge mixte, la carte
tenant 4 Gio de matrices du tronc (`--vram 4`) et le processeur tous les experts.

| Charge | Mesure | Avant | Après | Rapport |
| --- | --- | --- | --- | --- |
| CPU seul | experts routés | 7,2 s | 4,8 s | 0,66 [0,40 ; 0,69] |
| CPU seul | génération | 20,4 s | 18,2 s | 0,88 [0,86 ; 0,92] |
| Mixte | experts routés | 8,8 s | 6,2 s | 0,71 [0,70 ; 0,71] |
| Mixte | génération | 26,1 s | 25,4 s | 0,97 [0,94 ; 0,99] |

La taille de l'arène des experts est fixée : laissée au plan, elle change d'un chargement à l'autre sur cette machine, et des
courses y deviennent environ neuf fois plus lentes, avec les deux binaires, le temps passant alors dans le tronc et la tête.

Chaque binaire écrit dix fois le même texte en CPU seul, et les deux textes diffèrent. En charge mixte, le nouveau écrit dix
fois le sien ; l'ancien a écrit neuf fois le sien et une fois celui du nouveau, sans que la cause ait été cherchée.
