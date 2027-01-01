# 0204. Calculer par CUDA les matrices arrondies du tronc, sur six bits par défaut

- **Statut** : proposée
- **Date** : 2027-01-02
- **Tickets et PR liés** : #409, #403, #493 ; étend à CUDA l'[ADR 0120](0120-arrondir-sur-un-octet-les-matrices-bf16-de-la-carte.md), l'[ADR 0173](0173-proposer-d-arrondir-sur-six-bits-les-matrices-bf16-de-la-carte.md) et l'[ADR 0175](0175-arrondir-sur-six-bits-par-defaut.md), applique l'[ADR 0170](0170-choisir-chaque-optimisation-selon-le-materiel.md)

## Contexte

Vulkan et Metal arrondissent les matrices BF16 du tronc sur un octet ou six bits. CUDA les gardait en BF16 : 7,19 Go du tronc sur une carte de 16 Go. Sur la RTX 4060 Ti, un jeton y demande à peu près 45 experts au disque, et ce sont ces lectures qui durent. Chaque gigaoctet rendu par le tronc loge environ 280 experts de plus.

CUDA lisait aussi les poids du tronc une fois par jeton dans une passe de plusieurs jetons ; seuls les morceaux d'un prompt partageaient cette lecture.

## Décision

- **`cuda/tiles.cu` calcule les deux formats**, tels que l'hôte les prépare déjà (`packWhole8`, `packWhole6`). Les sommes suivent l'ordre de `matvecBf16` : une matrice arrondie donne les bits de la matrice BF16 qui tient les mêmes poids.
- **Les mêmes tuiles de 8 lignes × 8 jetons servent aux prompts, à l'encodeur de vision et aux passes de deux à huit jetons**, pour tous les formats. Le nombre de jetons (2, 4 ou 8) est connu du compilateur.
- **Avec CUDA, `sixBitTrunk` `auto` vaut six bits.** Le périphérique le déclare (`prefersWhole6`), comme Vulkan le fait selon ses matrices coopératives. Aucune mesure de vitesse n'entre dans ce choix, puisqu'il change les réponses (ADR 0175).
- `--six-bit-trunk off` garde un octet et `--whole-trunk off` les valeurs BF16 du modèle : les deux voies remplacées restent.
- HIP et Direct3D 12 gardent BF16.

## Mesures

GeForce RTX 4060 Ti 16 Go, Core i7-8700, 16 Go de RAM, Windows 11, pilote 617.42, Mistral 5 Nano, prompt de 34 jetons, 64 jetons à température 0, arène d'experts de 5 Gio, trois tours dont un dans l'autre ordre. Médiane, puis plus petite et plus grande valeur :

| | BF16 | Un octet | Six bits |
|---|---:|---:|---:|
| Génération (jetons/s) | 6,10 [5,83 ; 6,19] | 7,51 [7,41 ; 7,91] | **8,33** [7,98 ; 8,62] |
| Lecture du prompt (s) | 5,70 [5,65 ; 6,22] | 4,44 [4,12 ; 5,01] | 4,32 [3,94 ; 4,54] |
| Écart entre jetons, p50 (ms) | 162 | 131 | 117 |
| Écart entre jetons, p95 (ms) | 242 | 184 | 165 |
| Chargement (s) | 29,0 | 50,8 | 42,9 |
| Tronc sur la carte (Go) | 7,19 | 4,32 | 3,58 |
| Emplacements d'experts sur la carte | 2 117 | 2 912 | 3 133 |
| Lectures du disque par jeton | 42,7 | 32,1 | 29,9 |

Les réponses diffèrent d'une colonne à l'autre : elles ne font pas exactement le même travail.

Un prompt de 486 jetons, lu par morceaux de 32, 24 jetons écrits :

| | BF16 (une course) | Un octet (deux) | Six bits (deux) |
|---|---:|---:|---:|
| Lecture du prompt (s) | 81,2 | 68,2 ; 65,9 | 67,2 ; 64,6 |
| dont attente du disque (s) | 71,3 | 57,9 ; 57,4 | 57,7 ; 55,4 |
| Génération (jetons/s) | 4,43 | 5,88 ; 5,65 | 6,20 ; 6,03 |

Le disque prend l'essentiel de la lecture, où un octet et six bits se valent.

Les temps des produits seuls sont dans [CUDA](../inference/cuda.md#matrices-arrondies-et-passes-de-plusieurs-jetons). Seul, un produit sur six bits est plus rapide que sur un octet pour un jeton (86 µs contre 109), et plus lent pour huit (188 contre 146).

**Justesse** : aucune mesure nouvelle. Les poids arrondis sont ceux que l'ADR 0173 a examinés avec Vulkan ; son verdict reste `undecided`, et il n'a pas été refait avec les noyaux CUDA.

## Alternatives écartées

- **Un octet par défaut** : environ 11 % de moins en génération ici, parce qu'il laisse moins de place aux experts. Sur une carte qui tiendrait tous les experts, cet argument disparaît ; il resterait celui du produit d'un jeton.
- **Choisir au chargement par une mesure** : les réponses dépendraient de la charge de la machine.

## Conséquences

- Avec CUDA, les réponses à température 0 changent d'une version à l'autre de LocalMind.
- Le chargement dure 14 s de plus : l'hôte arrondit les matrices à chaque fois.
- Un long prompt, lu par morceaux, fait ses produits à huit jetons par tuile, où six bits coûtent plus qu'un octet. Cela ne se voit pas tant que le disque fait l'essentiel du temps ; sur une carte qui tiendrait tous les experts, ce serait à mesurer.
- Une seule carte a été mesurée.
