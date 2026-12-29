# 0069. Donner aux produits W4A8 de x86 des poids non signés

- **Statut** : proposée
- **Date** : 2026-12-22
- **Tickets et PR liés** : #312

## Contexte

Les produits entiers de x86 (`maddubs` en AVX2, `dpbusd` en AVX-512 VNNI) multiplient des octets non signés par des octets
signés. Les poids étant signés, les noyaux de l'[ADR 0016](0016-experts-entiers-w4a8.md) prenaient leur valeur absolue et
reportaient leur signe sur l'activation, pour chaque groupe, chaque ligne et chaque activation.

## Décision

Sur x86, la table de décodage donne **le poids doublé plus 12**, de 0 à 24, donc non signé. Chaque somme de quatre produits est
alors trop grande de douze fois la somme de ses quatre activations : cette correction, qui ne dépend pas des poids, est calculée
une fois par produit de matrice pour toutes ses lignes. AVX2 l'ajoute aux sommes ; en VNNI, `dpbusd` part d'elle, sans
instruction de plus.

La correction est faite **par voie, sur les entiers, avant leur conversion en flottants** : les huit accumulateurs reçoivent les
mêmes sommes qu'avant, et le contrat de l'ADR 0016 tient au bit près. Rien ne sature : une paire de produits vaut au plus
2 × 24 × 127 = 6 096. Le scénario `W4A8 integer products` compare chaque chemin à sa définition, poids et activations extrêmes
compris.

NEON multiplie des octets signés : son chemin ne change pas, ni le C++ simple.

## Alternatives écartées

- **Corriger une fois la ligne entière sommée** : il faudrait une correction par échelle de groupe, et les accumulateurs
  flottants ne recevraient plus les mêmes valeurs.
- **Garder aussi les anciens noyaux** : aucun processeur n'y gagne, et le C++ simple suffit comme point de comparaison.

## Conséquences

Un produit de matrice alloue, sur x86, un entier de 32 bits pour quatre activations.

## Mesures

Les deux versions dans le même programme, sur la même machine de la CI Windows (AMD EPYC 9V74, binaire sans `-march=native`,
machine virtuelle partagée), scénario `Speed of the expert products`, un expert sur un fil, meilleure de 40 passes :

| Chemin | Poids signés | Poids non signés |
| --- | --- | --- |
| AVX2 | 292 µs | 269 µs |
| AVX-512 VNNI | 324 µs | 277 µs |

Le gain **dans le moteur n'a pas été mesuré** : il demande un processeur x86 avec le modèle. Sur le M2, partager entre les dix
experts d'un token la quantification de leur latent, autre piste de #312, n'a pas été retenu : elle prend 0,4 µs par expert sur
environ 240, et vingt paires de courses n'ont montré aucun gain.
