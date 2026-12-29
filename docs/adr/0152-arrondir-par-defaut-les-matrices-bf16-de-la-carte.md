# 0152. Arrondir par défaut les matrices BF16 de la carte

- **Statut** : proposée
- **Date** : 2026-12-29
- **Tickets et PR liés** : #493

## Contexte

L'ADR 0120 a laissé `wholeTrunk` éteint : les réponses changent, et le verdict de qualité de l'ADR 0106 restait à prononcer, faute d'un jugement par le processeur, qui demande des heures. Depuis, ce réglage est devenu le plus grand écart restant entre LocalMind et un moteur concurrent sur la machine de développement, et la lecture des prompts n'y perd plus rien de mesurable.

## Décision

- **`wholeTrunk` est allumé quand personne n'a choisi.** Cette décision remplace la valeur par défaut de l'ADR 0120 ; le reste de celle-ci tient.
- `--whole-trunk off`, ou le réglage dans l'interface, rend les valeurs BF16 du modèle.
- Le moteur appelé directement, comme dans les tests, garde BF16 : c'est la référence. Le processeur et les autres API ne changent pas.

## Mesures

Radeon AI PRO R9700, Mistral 5 Nano, API compatible OpenAI, 256 jetons, moyenne de deux tours :

| Prompt | Éteint (jetons/s) | Allumé | Premier jeton, éteint | Allumé |
|---|---:|---:|---:|---:|
| Prose, 2 077 jetons | 59 | 77 | 1,88 s | 1,92 s |
| Code, 2 077 jetons | 67 | 81 | 1,96 s | 1,90 s |
| Prose, 11 439 jetons | 67 | 81 | 10,3 s | 10,4 s |

La justesse est celle de l'ADR 0120 : regret moyen de 0,0065 nat par jeton contre 0,0071 en BF16, et 22 questions sur 24 des deux côtés. **Le juge était Vulkan en BF16, pas le processeur** : au sens de l'ADR 0106, le verdict reste `undecided`. La valeur par défaut change malgré cela, par choix du mainteneur, au vu de ces chiffres.

## Alternatives écartées

- **Attendre le jugement du processeur** : il demande des heures, et rien dans les mesures faites n'indique une perte.
- **Décider au chargement par une mesure de vitesse** : les réponses dépendraient alors de la charge de la machine.

## Conséquences

- Avec Vulkan, les réponses à température 0 changent d'une version à l'autre de LocalMind.
- Qui prend Vulkan pour juge de la qualité doit demander `--whole-trunk off`.
- Une seule carte a été mesurée.
