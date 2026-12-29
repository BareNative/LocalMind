# 0153. Laisser l'arène manquer plus d'experts que la carte tient

- **Statut** : proposée
- **Date** : 2026-12-29
- **Tickets et PR liés** : #403, #493 ; remplace la limite de l'ADR [0151](0151-couvrir-les-experts-avec-l-arene-et-la-carte.md)

## Contexte

L'ADR 0151 garde le drafter tant que l'arène ne manque pas de plus d'experts que le quart des places du cache. Ce quart était prudent, pas mesuré. Sur la machine de développement, il ne laisse qu'environ 1 Gio de marge : quand les autres programmes prennent un peu plus de mémoire partagée, l'arène rétrécit (ADR 0150), le drafter n'est pas chargé, et la génération perd 15 %.

## Décision

- **L'arène peut manquer des trois quarts des experts que le cache peut tenir.** Le reste de l'ADR 0151 ne change pas.
- Le dernier quart reste pour les places qu'un prompt emprunte au cache.

## Mesures

Radeon AI PRO R9700, Mistral 5 Nano, `--run`, réglages par défaut, une course par case. « Manque » : les experts absents de l'arène, rapportés aux places du cache. Au-delà de la moitié, les courses viennent d'un prototype à la limite plus haute.

| Arène demandée | Manque | Prose, 2 077 jetons : génération (jetons/s) | Prose, 11 439 jetons | Lectures du disque |
|---|---:|---:|---:|---:|
| Celle du plan (environ 39 Gio) | 0,23 | 82,5 | 75,2 | 5 ; 6 |
| 38 Gio | 0,30 | 81,1 | | 6 |
| 36 Gio | 0,38 | 81,0 | 74,1 | 8 ; 16 |
| 34 Gio | 0,47 | 79,0 | | 20 |
| 31 Gio | 0,61 | 78,3 | 71,1 | 26 ; 36 |
| 28 Gio | 0,74 | 76,4 | | 80 |
| Sans drafter, 34 Gio | | 68,2 | 65,6 | 4 ; 11 |

La lecture des prompts ne change pas, les textes non plus.

## Alternatives écartées

- **La moitié** : le drafter serait perdu à partir de 34 Gio, alors qu'il y rapporte encore 15 %.
- **Aucune limite** : non mesuré au-delà de 0,74, et les lectures du disque augmentent vite à cet endroit.
- **Demander une arène plus petite d'emblée** : elle coûte jusqu'à 7 % ; mieux vaut n'y venir que si la mémoire manque.

## Conséquences

- Avec cette carte, le drafter tient tant que la mémoire partagée permet une arène d'environ 29 Gio, contre 39 avant.
- Mesuré avec un lien d'environ 25 Go/s. Un lien plus lent paierait davantage chaque expert récrit ; le plan ne choisit déjà cette voie que si le lien dépasse le processeur.
