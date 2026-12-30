# 0166. Calculer l'attention éparse par quatre têtes

- **Statut** : proposée
- **Date** : 2026-12-29
- **Tickets et PR liés** : #403, #493 ; complète les ADR [0121](0121-charger-une-fois-par-tete-ce-que-ses-valeurs-partagent.md) et [0143](0143-attendre-moins-dans-l-attention-et-le-routeur.md)

## Contexte

Après l'ADR [0165](0165-lire-d-avance-ce-qu-un-jeton-apporte-a-la-recurrence.md), l'attention éparse coûte 1,03 s de carte sur un prompt de 11 439 jetons, en trois passes de poids voisins :

- **les logits** : chaque invocation relit les 1 024 valeurs de requête de ses quatre têtes, les mêmes pour ses 63 voisines, et attend tous les huit nombres ;
- **les poids** : un groupe de travail par tête, où une seule invocation sur 64 fait la somme, dont l'ordre compte ;
- **les valeurs** : les seize têtes décodent chacune les mêmes valeurs.

## Décision

- **Les requêtes d'un groupe passent par la mémoire partagée**, chaque invocation en lisant une part. Les codes d'une clé sont lus par 32 mots.
- **Un groupe calcule les poids de quatre têtes**, et quatre invocations font chacune la somme d'une tête, en même temps.
- **Les valeurs sont décodées une fois pour quatre têtes, à partir de 32 jetons côte à côte.** En dessous, un groupe garde une tête : un jeton seul n'occupe pas la carte, et attendrait plus longtemps.
- L'ordre des sommes ne change pas, ni les bits. Le seuil est donc libre.

## Mesures

Radeon AI PRO R9700, Ryzen 9 3900X. Le banc `stepSpeed`, avec la même empreinte des bits partout ; 1 024 positions, seize têtes, une course :

| Jetons côte à côte | Valeurs une tête à la fois (µs) | Quatre têtes |
|---|---:|---:|
| 1 | 48 | 78 |
| 4 | 53 | 83 |
| 16 | 117 | 132 |
| 64 | 365 | 281 |

Le seuil de 32 est entre les deux dernières lignes ; il n'a pas été cherché plus finement. Il est le même pour toutes les cartes, et vient de cette seule carte.

Mistral 5 Nano, les deux versions en alternance, 64 jetons générés, mêmes réponses :

| Prompt | Lecture avant (jetons/s) | Lecture après |
|---|---:|---:|
| Prose, 11 439 jetons | 1 671 ; 1 634 | 1 769 ; 1 804 |
| Prose, 2 077 jetons | 1 370 ; 1 370 | 1 392 ; 1 354 |
| Code, 2 077 jetons | 1 292 ; 1 399 | 1 391 ; 1 404 |
| Français, 2 077 jetons | 1 272 ; 1 400 | 1 380 ; 1 467 |

Sur les prompts courts, le gain est du même ordre que l'écart entre deux courses. La génération ne change pas (300 jetons, prose et code).

## Alternatives écartées

- **Quatre têtes aussi pour un jeton seul** : 30 µs de plus par attention pendant la génération.
- **Décoder les valeurs par demi-précisions au lieu d'une table** : 0,45 s de carte contre 0,49 sur le prompt long, avec un prototype, mais la carte doit alors garder les sous-normaux des demi-précisions.

## Conséquences

- La dernière passe a deux formes, du même code.
- Les tests comparent un jeton seul et quarante côte à côte, bit pour bit, avec un nombre de têtes qui n'est pas un multiple de quatre.
