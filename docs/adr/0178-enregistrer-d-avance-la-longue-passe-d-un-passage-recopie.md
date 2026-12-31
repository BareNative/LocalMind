# 0178. Enregistrer d'avance la longue passe d'un passage recopié

- **Statut** : proposée
- **Date** : 2026-12-31
- **Tickets et PR liés** : #408 ; prolonge l'[ADR 0118](0118-enregistrer-d-avance-les-passes-du-drafter.md) et l'[ADR 0147](0147-reprendre-sept-jetons-apres-un-long-passage.md)

## Contexte

Quand le texte reprend un long passage, le moteur juge huit jetons par passe (ADR 0147). Pendant une passe, il enregistre d'avance celles d'un à quatre jetons (ADR 0118), jamais celle de huit. La carte
attendait donc l'enregistrement de chacune : 5 ms en régime établi, 17 à 30 ms pour les premières d'une réponse. Les plus longues pauses d'une réponse tombaient là : 82 et 75 ms sur `code-long`.

## Décision

- **Quand une passe recopie un passage, le moteur regarde si la suivante serait longue**, en supposant que le tronc accepte cette copie et le jeton qui la suit. C'est la règle de l'ADR 0147, appliquée quelques jetons
  plus loin.
- **Si oui, la longue passe est enregistrée la première**, avant celles d'un à quatre jetons : son enregistrement est le plus long à attendre.
- **La règle de l'ADR 0118 reste** : rien n'est enregistré si cela doit durer plus que la passe en cours. Tant que la durée d'une passe de cette longueur est inconnue, celle de la plus longue des passes plus courtes la remplace.

## Mesures

Mistral 5 Nano, Radeon AI PRO R9700, Vulkan, réglages par défaut, température 0. Mêmes textes avant et après.

| | Avant | Après |
|---|---:|---:|
| Réécriture d'une fonction, 1 348 jetons, en jetons/s, deux courses | 131,0 ; 131,5 | 135,8 ; 135,1 |
| Passe de huit jetons, moyenne de cette réécriture | 42,9 ms | 35,7 ms |
| Plus longue pause de `code-long`, une course | 85,6 ms | 58,5 ms |

Les six prompts du travail figé, qui se répètent peu, ne changent pas de façon mesurable (une course chacun, de 0 à +4 %).

## Alternatives écartées

- **Préparer une passe de huit jetons à chaque fois** : 5 ms de processeur par passe pour un programme presque toujours perdu, à la place d'une passe courte.

## Conséquences

- Si la copie est refusée, la longue passe est perdue, et il a pu manquer du temps pour les courtes.
- Le programme de quatre jetons qui suit un refus n'a plus de place quand la longue passe est préparée.
- Les pauses qui restent viennent surtout des experts absents de la carte, une centaine et plus dans ces passes.
