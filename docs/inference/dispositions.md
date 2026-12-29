# Coût des dispositions : surcoût mémoire et réutilisation nécessaire

[Étude](README.md) · [Mémoire et exécution multi-GPU](placement.md) · [ADR 0042](../adr/0042-dispositions-verifiees.md)

La référence est la disposition compacte : les octets du checkpoint, lus là où ils sont. Une autre forme coûte une
fabrication (conversion, copie) et ne se paie en temps que si un produit avec elle est plus rapide, à partir de
`fabrication / (produit compact − produit)` utilisations.

## Mesures

Apple M2 (MoltenVK pour le GPU), une matrice BF16 de 4096 × 4096 aux poids aléatoires, meilleur de douze passes (trois pour
les envois au GPU), poste non isolé. Pour les refaire :

```sh
LOCALMIND_TEST_TIMING=1 build/localmind_tests --exact "Cost and break-even of packed layouts against compact BF16"
```

| Forme | Mémoire | Fabrication | Un produit | Rentable en temps à partir de |
|---|---|---|---|---|
| CPU, BF16 compact mappé | 32,0 Mio | aucune | 2,46 à 2,49 ms | référence |
| CPU, FP8 | 16,5 Mio (−48 %) | 18,8 à 19,0 ms | 2,85 à 2,93 ms | jamais |
| GPU, BF16 compact | 32,0 Mio | envoi 1,9 ms | 4,0 à 5,3 ms | référence |
| GPU, FP8 | 16,5 Mio (−48 %) | 18,3 à 18,5 ms de plus | 5,4 ms | jamais |
| Lignes recopiées à un pas de 8256 octets | +0,8 % | 1,6 à 1,7 ms | non mesuré | aucun noyau ne le lit |
| Lignes recopiées à un pas de 12 288 octets | +50 % | 2,1 ms | non mesuré | aucun noyau ne le lit |
| Copie alignée privée d'un tenseur mal aligné | +100 % | 1,1 ms, une fois | celui du compact | obligatoire, pas un gain |

Les deux passes donnent les bornes citées. Le produit BF16 sur le GPU varie de 4,0 à 5,3 ms d'une passe à l'autre : ses
écarts avec le FP8 ne se lisent pas en deçà de cette dispersion.

Ce que cela dit : le FP8 se justifie par la mémoire qu'il libère (un tronc qui tient, un cache d'experts plus grand), pas par
le temps d'un produit sur cette machine. Une carte dont la bande passante mémoire limite le produit peut répondre autrement ;
elle demande sa propre mesure.

## Remplissage qu'un alignement des lignes imposerait aux experts de Mistral 5 Nano

Calculé, non mesuré : les experts ont des poids MXFP4 de 4096 × 768 (`w1`) et 768 × 4096 (`w2`), avec un octet d'échelle pour
32 poids.

| Plan | Octets par ligne | Pas de 64 octets | Pas de 256 octets |
|---|---|---|---|
| `w1`, codes | 384 | +0 % | +33 % |
| `w1`, échelles | 24 | +167 % | +967 % |
| `w2`, codes | 2048 | +0 % | +0 % |
| `w2`, échelles | 128 | +0 % | +100 % |

Les experts restent donc compacts, dans le fichier, l'arène en RAM et la mémoire du GPU.

## GPU discret : RTX 4060 Ti sous Windows

Intel i7-8700, 16 Gio de RAM, RTX 4060 Ti 16 Gio (pilote 617.42), MSVC, machine au repos, deux passes (leurs bornes sont
données).

| Forme | Mémoire | Fabrication | Un produit | Rentable en temps à partir de |
|---|---|---|---|---|
| CPU, BF16 compact mappé | 32,0 Mio | aucune | 0,95 à 1,10 ms | référence |
| CPU, FP8 | 16,5 Mio (−48 %) | 326 à 335 ms | 0,73 à 0,74 ms | 920 à 1530 utilisations |
| GPU, BF16 compact | 32,0 Mio | envoi 8,0 à 8,2 ms | 0,47 à 0,49 ms | référence |
| GPU, FP8 | 16,5 Mio (−48 %) | 322 à 331 ms de plus | 0,44 à 0,51 ms | de 11 000 utilisations à jamais |
| Lignes recopiées à un pas de 8256 octets | +0,8 % | 3,6 ms | non mesuré | aucun noyau ne le lit |
| Lignes recopiées à un pas de 12 288 octets | +50 % | 4,9 à 5,1 ms | non mesuré | aucun noyau ne le lit |
| Copie alignée privée d'un tenseur mal aligné | +100 % | 8,7 ms, une fois | celui du compact | obligatoire, pas un gain |

La fabrication du FP8 est ici bien plus lente que sur le M2 : ne pas transposer un seuil d'une machine à l'autre.

### Mémoire paginable, verrouillée ou importée

De l'arène de l'hôte à la mémoire de la carte, trois voies (`lm::hw::measureUploadRoutes`), chacune vérifiée octet par octet :
la copie dans un tampon de transit depuis des pages ordinaires (le chemin du moteur), la même depuis des pages verrouillées
(`VirtualLock`, `mlock`), et la copie par la carte des pages importées (`VK_EXT_external_memory_host`), sans transit. Médiane
de 64 transferts, p95 entre parenthèses.

| Voie | Un expert (3456 Kio) | 64 Mio | Mise en place, une fois |
|---|---|---|---|
| Transit, pages ordinaires | 0,93 à 1,00 ms (0,96 à 1,07) | 15,8 à 16,1 ms (16,7 à 17,0), 4,2 Go/s | aucune |
| Transit, pages verrouillées | 0,94 à 0,98 ms (1,00 à 1,09) | 15,8 à 16,2 ms (16,2 à 24,5), 4,2 Go/s | 20 ms pour 28 Mio, 92 ms pour 256 Mio |
| Pages importées | 0,65 à 0,68 ms (0,68 à 0,69) | 10,5 à 10,7 ms (10,8 à 10,9), 6,3 Go/s | 2,5 à 69 ms |

Verrouiller les pages ne change rien au chemin existant ici. L'import supprime la recopie et gagne environ un tiers sur cette
carte ; le moteur ne l'emploie pas. L'adopter demande de vérifier la durée de vie de l'arène pendant les copies et l'effet de
bout en bout (#236).

```sh
LOCALMIND_TEST_TIMING=1 build/localmind_tests --exact "Every route from a host arena to the device gives the bytes of the arena"
```

## Ce qui n'est pas mesuré

- **Placement NUMA** : le M2 et le i7-8700 n'ont qu'un nœud. Rien n'est conclu pour une machine à plusieurs processeurs.
- **Mémoire réellement non cohérente** : aucune des cartes essayées n'en propose. Le chemin est exercé en le forçant.
- **GPU à mémoire unifiée** : les voies d'envoi n'y ont pas été comparées.
