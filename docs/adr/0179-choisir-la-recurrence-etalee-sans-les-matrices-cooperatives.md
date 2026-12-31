# 0179. Choisir la récurrence étalée sans les matrices coopératives

- **Statut** : proposée
- **Date** : 2026-12-31
- **Tickets et PR liés** : #504, #493 ; précise l'[ADR 0108](0108-etaler-la-recurrence-gdp-sur-les-sous-groupes.md) et suit l'[ADR 0170](0170-choisir-chaque-optimisation-selon-le-materiel.md)

## Contexte

`gdp_recur_wide.comp` étale la récurrence GDP sur les sous-groupes (ADR 0108). Il n'ouvrait qu'avec les matrices coopératives, dont il n'emploie rien : une carte sans matrices BF16 ou FP8, comme la Radeon 8060S
sous Windows, gardait la récurrence d'une ligne par invocation. Le compilateur de shaders avait la même contrainte : s'il refusait une matrice, il laissait aussi celui-là de côté.

## Décision

- **La récurrence étalée a son propre contrôle** : une taille de sous-groupe que l'on peut demander, des sous-groupes entiers et leurs sommes. Elle se compile avec les shaders ordinaires.
- **Avec les matrices coopératives, elle reste employée d'office**, comme avant : les réponses ne changent pas.
- **Sans elles, une mesure au chargement choisit** : la même récurrence de 32 jetons au plus par les deux voies. La récurrence étalée est prise si elle va **au moins deux fois plus vite**. Près de l'égalité, les
  réponses changeraient d'un chargement à l'autre pour rien, puisque les deux voies n'ont pas les mêmes bits.
- **La mesure vaut pour tout le processus** : deux moteurs du même processus, sur la même carte et pour les mêmes dimensions, répondent pareil.
- `LOCALMIND_WIDE_RECURRENCE=0` ou `1` impose la voie. `LOCALMIND_NO_COOPMAT=1` ne retire plus que les matrices.

## Mesures

Mistral 5 Nano, Radeon AI PRO R9700, Vulkan, prompt de 2 077 jetons, une course chacune :

| Matrices coopératives | Récurrence | Lecture (jetons/s) | Mixeurs GDP, lecture et 256 jetons |
|---|---|---:|---:|
| oui | étalée (par défaut) | 1 547 | 0,65 s |
| oui | une ligne par invocation | 648 | 2,89 s |
| non | étalée (choisie par la mesure) | 265 | 4,21 s |
| non | une ligne par invocation | 217 | 6,24 s |

Rien n'a été mesuré sur la Radeon 8060S : le ticket #504 reste ouvert pour elle.

## Alternatives écartées

- **Choisir sur la seule capacité du pilote** : elle dit ce qui peut tourner, pas ce qui est plus rapide (ADR 0170).
- **Mesurer aussi avec les matrices coopératives** : l'écart y est de plus de quatre fois sur la seule carte mesurée, et un mauvais tirage changerait les réponses d'un réglage déjà jugé.

## Conséquences

- Sur une carte sans matrices coopératives, les réponses peuvent changer avec cette version.
- `description()` dit la voie prise (`wideRecurrence`) et les deux temps (`recurrenceMeasured`).
- lavapipe a maintenant les deux voies : la CI les compare au processeur.
