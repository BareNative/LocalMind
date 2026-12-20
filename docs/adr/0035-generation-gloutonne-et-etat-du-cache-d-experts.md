# 0035. La génération gloutonne sur GPU dépend de l'état du cache d'experts

- **Statut** : proposée
- **Date** : 2026-12-20
- **Tickets et PR liés** : #118, #115, #117, #151 ; complète l'ADR 0010

## Contexte

Avec un cache d'experts sur le GPU, un expert routé est calculé par la carte s'il y est, par le processeur sinon. Les deux
résultats diffèrent aux derniers bits : l'accumulation des produits ne se fait pas dans le même ordre. Deux lectures du
même prompt ne placent pas les mêmes experts dans le cache, puisque le cache suit ce que le routeur demande et que la
lecture par morceaux demande les experts de plusieurs tokens à la fois.

Mesuré le 2026-12-20 sur Mistral 5 Nano, Radeon AI PRO R9700 (RADV), un prompt de 81 tokens lu un à un puis par morceaux de 32,
huit tokens générés en gloutonnerie, chaque lecture partant d'un cache d'experts vide :

| Experts que le cache peut tenir | accès au cache / experts calculés par le CPU (un à un) | (par morceaux) | écart maximal entre les logits |
| --- | --- | --- | --- |
| 0 | 0 / 0 | 0 / 0 | 0 |
| 2 000 | 14 331 / 10 589 | 9 353 / 15 567 | 1,47 |
| 7 230 | 19 324 / 5 596 | 12 600 / 12 320 | 2,50 |

Sans cache, les deux lectures donnent les mêmes logits au bit près. Avec un cache, elles se répartissent différemment entre
la carte et le processeur, et les logits s'écartent de une à plusieurs unités : l'erreur de dernier bit d'un expert se propage
de couche en couche. Sur ces huit tokens le choix glouton reste le même ; il change quand deux candidats
sont proches (le cinquième token du ticket #118, 1413 contre 42182). La NVIDIA RTX 4060 Ti sous Windows (#151) montre la
même chose : un seul pas BF16 sur une entrée déplace les logits jusqu'à 3,4.

## Décision

Nous disons que la génération gloutonne sur GPU, avec un cache d'experts qui n'est pas complet, ne se reproduit pas d'une
lecture à l'autre : elle dépend de ce que le cache contenait. Nous ne cherchons pas à rendre les deux calculs identiques au
bit près (ce serait faire suivre au processeur l'ordre d'accumulation de chaque shader, de chaque pilote).

Les scénarios qui comparent deux lectures bit pour bit chargent le moteur avec `LoadOptions::deviceExperts = 0` : le processeur
calcule alors tous les experts, et c'est la référence de l'ADR 0004. Le scénario « Greedy generation at several sizes of the
device expert cache » mesure l'écart à plusieurs tailles de cache : sans cache, il exige les mêmes jetons et les mêmes logits ; avec un
cache, il affiche l'écart et ne vérifie que ce qui n'en dépend pas (logits finis, cache utilisé), faute de borne garantie.

## Alternatives écartées

- **Reproduire l'ordre des shaders sur le processeur** : lié à chaque pilote et à chaque GPU, et le processeur y perdrait ses
  chemins vectorisés.
- **Calculer tous les experts sur la carte ou tous sur le processeur à chaque token** : le premier ne tient pas en VRAM, le
  second supprime le cache.
- **Exiger que les lectures ne se séparent qu'entre des candidats proches** (par exemple parmi les trois meilleurs) : aucune borne
  de ce genre n'est établie, et elle pourrait échouer sur un autre GPU ou un autre prompt.
- **Tolérance sur les logits** : l'écart observé (jusqu'à 2,5 ici) est trop grand pour borner utilement un changement de jeton.

## Conséquences

- Un test qui compare des générations doit fixer `deviceExperts = 0`, ou accepter qu'un jeton change entre deux candidats proches.
- L'ADR 0010 reste vraie : la spéculation, qui change ce que le cache contient, peut changer les jetons sur GPU.
- Si un jour les produits d'un expert s'accumulent dans un ordre que le CPU et la carte partagent, cette ADR sera remplacée.
