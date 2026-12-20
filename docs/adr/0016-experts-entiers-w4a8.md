# 0016. Calculer au choix les experts routés en entiers (W4A8)

- **Statut** : proposée
- **Date** : 2026-12-19
- **Tickets et PR liés** : #6, #50, #51, #52

## Contexte

Les experts routés sont des matrices MXFP4 : des codes E2M1 et une échelle par groupe de 32 poids. Le chemin de référence les
décode en flottants. Les codes E2M1 doublés tiennent exactement dans un int8, et l'implémentation de référence de Mistral a des
noyaux (`csrc/rocm/mxfp4_w4a8_gemv_rdna3.cu`) qui quantifient l'activation en int8 et réduisent chaque groupe avec des
produits scalaires entiers. Les activations int8 ne sont pas les activations FP8 de l'entraînement : ce chemin change les
sorties.

## Décision

Un chemin entier est **proposé** (`--int8-experts`, `integerExperts`) ; le chemin flottant reste le défaut et la référence.

- **Activation** : par groupe de 32, `m = max(amax, 127e-12)`, `échelle = m / 127`, `q = arrondi(127 x / m)` (au plus proche,
  pair en cas d'égalité) dans [-127, 127]. C'est la règle du noyau de référence, `arrondi(x / échelle)`, écrite pour que
  toute machine donne les mêmes entiers : les activations des experts sont en BF16, donc `127 x` est exact et le quotient est
  soit une égalité, soit loin d'une égalité, alors que `x / échelle` tombe près de `.5` pour des valeurs courantes
  (`amax / 2`) et dépend de l'arrondi de la division.
- **Pas de FP8 avant l'int8** : le chemin entier part de l'activation non arrondie, comme le noyau de référence, au lieu
  d'enchaîner deux arrondis.
- **Version choisie à l'exécution** selon le processeur (AVX-512 VNNI, AVX2, NEON avec produits scalaires, C++ simple), les
  instructions étant activées fonction par fonction : un binaire compilé sans `-march=native` profite de ce que la machine a.
- **Contrat d'accumulation**, que chaque version (AVX2, AVX-512 VNNI, NEON, scalaire) reproduit au bit près : huit
  accumulateurs flottants, l'accumulateur `j` recevant pour chaque groupe la somme entière des poids `4j` à `4j+3` multipliée
  (FMA) par le produit de l'échelle des poids et de celle de l'activation ; les huit s'additionnent dans l'ordre du produit
  flottant.
- **GPU** : quand le pilote expose les produits scalaires entiers condensés (`shaderIntegerDotProduct`), les experts sont
  calculés par un second shader, les deux activations étant quantifiées sur la carte avec les mêmes entiers que le
  processeur. Sinon la carte garde son shader flottant, et le processeur calcule alors lui aussi en flottants : ce qui est
  calculé ne dépend pas du contenu du cache. La division d'un pilote n'étant pas exacte, le shader reconnaît les égalités à
  `|t| × 4e-6` près, avec `t = 127 x / amax` : pour des activations BF16, `t` est une égalité ou en est à au moins
  `|t| / 65 000`.

## Alternatives écartées

- **Arrondir en FP8 puis en int8** : garde l'émulation de l'entraînement, mais perd deux fois de la précision et s'écarte du
  noyau de référence. Mesuré ci-dessous.
- **Remplacer le chemin flottant** : il n'y aurait plus de référence pour mesurer l'écart (ADR 0004).
- **Échelles d'activation en puissances de 2** : la multiplication par l'échelle resterait nécessaire pour l'échelle des
  poids, et la précision de l'int8 serait moins bien utilisée.

## Conséquences

Deux arithmétiques à maintenir pour les experts. Une conversation générée avec les experts entiers ne se compare pas bit à bit
à la référence ; les chemins entiers se comparent entre eux.

## Mesures

Ryzen 9 3900X (AVX2, sans VNNI), Mistral 5 Nano.

**Vitesse.** Un expert (768 × 4 096 puis 4 096 × 768, poids aléatoires) sur un fil, meilleure de 40 passes, scénario
`Speed of the expert products` avec `LOCALMIND_TEST_TIMING=1` : 669 µs en flottants, 344 µs en entiers (1,95 fois plus vite,
quantification des activations comprise).

Dans le moteur, le gain est bien plus petit : `--run --cpu --mtp off --no-prefetch`, 40 tokens, température 0, trois
répétitions, les experts routés passent de 63 à 65 ms par token à 57 à 58 ms (1,1 fois), et la génération de 3,5 à 3,6 tokens/s
à 3,6 à 3,7. Sur douze fils, les experts ne sont manifestement pas limités par le seul calcul d'un cœur ; la part de la
mémoire et de la répartition entre les fils n'a pas été mesurée.

**Par version.** Même scénario, un expert sur un fil, sur le Ryzen et sur les machines de la CI qui ont les autres
instructions (binaires sans `-march=native`, machines virtuelles partagées : à lire ligne par ligne, pas d'une ligne à
l'autre).

| Processeur | C++ simple | AVX2 | AVX-512 VNNI | NEON dotprod |
| --- | --- | --- | --- | --- |
| AMD Ryzen 9 3900X (`-march=native`) | 3 629 µs | 331 µs | — | — |
| Intel Xeon Platinum 8573C (CI Linux) | 3 542 µs | 475 µs | 456 µs | — |
| AMD EPYC 7763 (CI Windows) | 7 476 µs | 416 µs | — | — |
| Apple M1 virtualisé (CI macOS) | 2 215 µs | — | — | 277 µs |

AVX-512 VNNI ne gagne presque rien sur AVX2 (4 % ici) : le temps passe surtout à décoder les poids et à accumuler en
flottants, ce que les deux font de la même façon. La version en C++ simple ne sert que de repli, et peut être plus lente que
le produit flottant. Windows sur ARM n'a été ni compilé ni essayé.

**Écart des sorties.** Trois prompts (anglais, français, code), 453 positions de réponse générées par la référence puis relues
par chaque chemin (les mêmes tokens). Mesuré avec l'arrondi `x / échelle`, qui ne donne d'autres entiers que près des égalités. La divergence est celle de Kullback-Leibler depuis la référence (flottants, activations
FP8).

| Chemin | même token le plus probable | divergence moyenne | la plus grande |
| --- | --- | --- | --- |
| Experts entiers (retenu) | 429 / 453 (94,7 %) | 0,0138 | 0,17 |
| Experts entiers après arrondi FP8 (écarté) | 431 / 453 (95,1 %) | 0,0154 | 0,68 |
| Pour comparaison : tout le modèle sans émulation FP8 (`--full-precision`) | 434 / 453 (95,8 %) | 0,0111 | 0,15 |

Le chemin entier s'écarte de la référence à peu près autant que le mode sans émulation FP8, qui existe déjà. Ces chiffres ne
disent rien de la qualité des réponses, qui n'a pas été évaluée.

**Sur le GPU.** Dix experts en une soumission, meilleure de 40 passes (`Speed of the expert products`).

| Carte | shader flottant | shader entier |
| --- | --- | --- |
| Radeon AI PRO R9700 (RADV) | 320 à 370 µs | 360 à 390 µs |
| llvmpipe (lavapipe, 256 bits) | 19 à 20 ms | 7 à 8 ms |

Sur la R9700, le noyau entier **n'apporte rien**. Le temps n'y est donc pas dans les multiplications ; où il est (lecture des
poids, décodage des codes) n'a pas été mesuré. Dans le moteur (`--run`, 200 tokens, profil rempli, six paires alternées), les
experts prennent 12 ms par token dans les deux cas et la génération passe de 13,6 à environ 14 tokens/s : le processeur, qui
calcule les quelques experts absents du cache, y va plus vite.

Par rapport au processeur, les experts entiers de la carte sont aussi proches que les flottants (quelques 1e-5 de la plus
grande sortie) ; ils ne sont pas égaux au bit près, l'ordre des additions flottantes n'étant pas le même.
