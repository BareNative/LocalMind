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

## Ce qui n'est pas mesuré

- **Mémoire épinglée** : le moteur envoie au GPU par un seul tampon de transit visible et cohérent. Il n'y a pas de second
  chemin auquel le comparer ; le temps d'envoi ci-dessus est celui du chemin existant.
- **Placement NUMA** : le M2 n'a qu'un nœud. Rien n'est conclu pour une machine à plusieurs processeurs.
- **GPU discrets** : aucune mesure ici.
