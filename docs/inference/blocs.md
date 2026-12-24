# Lire les poids par blocs de 16 octets sous Vulkan

[Architecture](README.md) · [Lignes par groupe](lignes.md) · [Protocole de mesure](mesures.md) · [ADR 0081](../adr/0081-lire-les-poids-vulkan-par-blocs-de-16-octets.md)

Les shaders des produits lisaient leurs poids par mots de 4 octets. Ils les lisent maintenant par `uvec4`, sur une seconde déclaration du
même tampon. Chaque invocation prend à son tour un bloc entier :

| Produit | Un tour | Poids lus par une invocation à chaque tour |
|---|---:|---|
| BF16 | 1024 colonnes | 16, soit 32 octets |
| FP8 | 1024 colonnes | 16, soit 16 octets |
| Experts MXFP4 | 2048 colonnes | un groupe de 32 codes, soit 16 octets, et son échelle, lue une fois |

Cela ne vaut qu'en dessous de 64 lignes par groupe. À 64, le choix des cartes intégrées et des autres marques, les plages de colonnes et leurs bits n'ont pas changé.

L'alignement est garanti : les matrices commencent à un multiple de 16 octets, et les places des experts aussi.

## Les produits seuls

Radeon AI PRO R9700 (RADV, Mesa 26.2.4), Ryzen 9 3900X, le 23 décembre 2026. Médiane de trois courses alternées ; poids hors du cache :

| Produit | Avant | Après | Rapport |
|---|---:|---:|---:|
| 20 FP8, 768 × 3072 | 341 µs | 221 µs | 0,65 |
| 20 FP8, 3072 × 3072 | 782 µs | 511 µs | 0,65 |
| 20 FP8, 8192 × 3072 | 1,66 ms | 1,07 ms | 0,64 |
| Un BF16, 4096 × 4096 | 126 µs | 112 µs | 0,88 |
| Un BF16, 12288 × 4096 | 249 µs | 221 µs | 0,89 |
| Un BF16, 4096 × 12288 | 250 µs | 219 µs | 0,88 |
| Dix experts, aller et retour | 189 µs | 155 µs | 0,82 |

Les horloges de la carte sont laissées au pilote : d'une course à l'autre, un même produit FP8 prend de 547 à 815 µs avant le changement. Seuls les rapports se
lisent, et ils vont de 0,63 à 0,75 pour ce produit. Les grands produits BF16 gagnent peu : ils lisaient déjà près de ce que la mémoire de la carte donne.

## Le modèle entier

Deux constructions en courses alternées, `--run` à température nulle, le même prompt et 160 jetons au plus. La première paire n'est pas comptée. Rapport
médian des paires et son intervalle à 95 % ; un rapport sous 1 est à l'avantage des blocs pour les durées, au-dessus de 1 pour les vitesses.

| Métrique | Ministral 8B, 6 paires | Mistral 5 Nano, 8 paires |
|---|---|---|
| Écart entre jetons, p50 | 44,7 → 39,2 ms ; 0,880 (0,863 à 0,904) | 57,9 → 55,2 ms ; 0,963 (0,927 à 0,999) |
| Écart entre jetons, p95 | 47,4 → 41,9 ms ; 0,865 (0,854 à 0,922) | 83,2 → 77,9 ms ; 0,969 (0,876 à 1,052) |
| Premier jeton | 3,30 → 2,57 s ; 0,773 (0,751 à 0,791) | 4,68 → 4,26 s ; 0,907 (0,894 à 0,927) |
| Lecture du prompt (jetons/s) | 34,2 → 44,0 ; 1,294 (1,265 à 1,331) | 26,9 → 29,6 ; 1,105 (1,079 à 1,114) |
| Génération (jetons/s) | 22,4 → 25,4 ; 1,137 (1,100 à 1,159) | 16,7 → 17,4 ; 1,030 (0,949 à 1,063) |

Ministral 8B écrit le même texte des deux côtés. Mistral 5 Nano n'écrit jamais deux fois le même, **pas même avec la même construction**
([ADR 0035](../adr/0035-generation-gloutonne-et-etat-du-cache-d-experts.md)). Le gain y est plus petit parce que les experts que la carte n'a pas,
environ 2 000 par course, sont calculés par le processeur.

Ce ne sont pas des courses de `--benchmark` : la commande compare deux réglages d'un même exécutable, pas deux constructions.

## Ce qui n'est pas mesuré

- Les autres cartes AMD dédiées, qui prennent aussi une ligne par groupe.
- Une carte intégrée ou d'une autre marque avec moins de 64 lignes par groupe.
