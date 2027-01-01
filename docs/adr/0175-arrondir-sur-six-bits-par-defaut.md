# 0175. Arrondir sur six bits par défaut

- **Statut** : proposée
- **Date** : 2026-12-31
- **Tickets et PR liés** : #409, #493 ; change la valeur par défaut de l'[ADR 0173](0173-proposer-d-arrondir-sur-six-bits-les-matrices-bf16-de-la-carte.md), applique l'[ADR 0170](0170-choisir-chaque-optimisation-selon-le-materiel.md)

## Contexte

L'ADR 0173 laissait les six bits éteints : la marge de qualité n'est tenue que de justesse, et deux textes longs n'y gagnent rien. Depuis, les autres pistes ne rendent plus que quelques pour cent, et `prose-long` reste presque à égalité avec Strata (1,02 en génération, trois paires).

## Décision

- **`sixBitTrunk` vaut `auto` quand personne n'a choisi** : six bits là où la carte a aussi des matrices coopératives pour ces poids, un octet ailleurs. Sans elles, un prompt se lirait par produits de quelques jetons, plus lentement qu'avec un octet (ADR 0173).
- **Ce choix ne dépend que de ce que le pilote déclare**, jamais d'une mesure de vitesse : les réponses ne doivent pas dépendre de la charge de la machine (ADR 0152).
- `--six-bit-trunk off` rend les huit bits, `on` impose les six. `--whole-trunk off` rend toujours les valeurs BF16 du modèle, quel que soit ce réglage.
- La description du moteur dit ce qui sert (`sixBitTrunk`).
- Le moteur appelé directement, comme dans les tests, garde BF16.

## Mesures

Radeon AI PRO R9700, Mistral 5 Nano, `develop` à `46f3207`, 256 jetons à température 0, deux tours alternés, jamais la première réponse après le chargement :

| Prompt | Huit bits (jetons/s) | Six bits | Écart |
|---|---:|---:|---:|
| Prose, 2 077 jetons | 91,6 | 97,7 | +6,7 % |
| Code, 2 077 jetons | 90,0 | 97,1 | +7,8 % |
| Prose, 11 439 jetons | 80,7 | 93,9 | +16,4 % |
| Français, 11 439 jetons | 94,3 | 91,5 | −3,0 % |

Les réponses diffèrent : les deux colonnes ne font pas exactement le même travail.

La justesse est celle de l'ADR 0173 : un regret de 0,0005 sous celui de Strata [−0,0022 ; 0,0019] pour 0,002 permis, et 53 questions sur 54 contre 51. **Le juge est Vulkan en BF16, pas le processeur** : au sens de l'[ADR 0106](0106-aussi-bon-que-strata.md), le verdict reste `undecided`. La valeur par défaut change malgré cela, par choix du mainteneur, au vu de ces chiffres.

## Alternatives écartées

- **Allumer partout** : la lecture des prompts ralentirait sur les cartes sans matrices coopératives.
- **Mesurer la vitesse au chargement** : les réponses changeraient d'un chargement à l'autre.

## Conséquences

- Avec Vulkan, les réponses à température 0 changent d'une version à l'autre de LocalMind.
- La lecture d'un prompt perd jusqu'à 5 % (ADR 0173), et certains textes longs ralentissent un peu.
- Une seule carte a été mesurée.
