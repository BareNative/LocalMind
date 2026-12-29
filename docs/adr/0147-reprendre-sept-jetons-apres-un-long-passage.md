# 0147. Reprendre sept jetons après un long passage

- **Statut** : proposée
- **Date** : 2026-12-29
- **Tickets et PR liés** : #408, #493 ; prolonge l'[ADR 0145](0145-proposer-la-suite-d-un-passage-deja-lu.md) grâce à l'[ADR 0146](0146-charger-une-fois-les-entrees-de-quelques-jetons.md)

## Contexte

La suite d'un passage déjà lu était reprise par trois jetons au plus, comme les propositions du drafter. Une passe de huit jetons ne relit plus ses entrées à chaque ligne : elle peut être rentable si ses jetons sont acceptés.

Mais elle manque beaucoup d'experts. En réécriture de code, une passe de huit jetons en demandait 148 absents de la carte. Or la carte ne garde que 32 de ceux qu'elle lit chez l'hôte. Les autres étaient relus par les passes suivantes.

## Décision

- **Jusqu'à sept jetons repris d'un coup, si seize jetons de suite reviennent.** En dessous, trois au plus, comme avant.
- **Seulement si c'est rentable sur la machine.** Le moteur tient la durée moyenne de ses passes, par longueur. Si un jeton coûte un quart de plus dans une longue que dans les courtes, il s'en tient à trois, et réessaie une fois sur 32. À température non nulle, il ne consulte pas ces durées : un tirage à graine fixée doit rester reproductible.
- **Le réglage `repeatTokens`** (`--repeat-tokens`, 1 à 7) borne la reprise ; 3 rend le comportement précédent.
- **Une place pour 56 experts du cache, entre 32 et 128**, garde les experts lus chez l'hôte. Les petites cartes restent à 32. `placesOfReadExperts` dit combien il y en a.

## Mesures

Mistral 5 Nano sur Radeon AI PRO R9700, tronc entier, 700 jetons à température 0, une course chacune, en jetons/s, mêmes réponses. La première colonne est la révision précédente ; les deux autres ont les nouvelles places.

| Texte | Avant | `--repeat-tokens 3` | 7 (par défaut) |
|---|---:|---:|---:|
| Réécriture de code | 118,4 | 137,6 | 149,1 |
| Prose | 81,3 | 82,9 | 81,2 |
| Français | 93,6 | 94,6 | 92,4 |
| Code | 82,4 | 84,1 | 83,4 |

La première colonne vient d'une série faite quelques minutes plus tôt ; la réécriture y avait donné 129,0 dans la série d'avant. En prose et en code, les propositions sont les mêmes à 3 et à 7 : ces écarts-là sont du bruit. La règle définitive, avec la marge d'un quart, a donné 148,0, 144,8 et 145,3 en réécriture, et 91,6 en français. Avec les réglages par défaut, la réécriture passe de 82,6 à 84,7.

## Alternatives écartées

- **Sept jetons dès que la longueur reconnue le permet** (dix jetons) : 2 à 4 % de moins en prose et en français, où ces reprises sont plus souvent refusées.
- **Seize jetons reconnus ou douze** : pas d'écart mesurable ; seize se trompe moins.
- **Une seule lecture d'un expert pour tous les jetons d'une passe** : aucun gain, les caches de la carte le font déjà.

## Conséquences

- Sur cette carte, le cache perd 138 places sur 7 247 : 96 pour les experts lus chez l'hôte, le reste pour l'état de quatre jetons de plus.
- Le rapport 1/56 et le plafond de 128 n'ont été mesurés que sur une carte de 32 Go.
- À température 0, le nombre de propositions dépend désormais de durées mesurées, mais pas les réponses.
