# 0181. Reprendre un prompt en son milieu

- **Statut** : proposée
- **Date** : 2026-12-31
- **Tickets et PR liés** : #9 ; prolonge l'[ADR 0149](0149-garder-les-conversations-quittees.md)

## Contexte

La mémoire récurrente ne revient pas en arrière. Le moteur ne pouvait donc repartir que de l'état vivant, de la fin du dernier prompt, ou de la fin d'une conversation quittée. Un prompt qui s'écartait plus tôt était relu en entier :
même document avec une autre consigne à la fin, dernière question reformulée, retour à une conversation avec une autre suite.

Lire un prompt sur la carte recopie déjà l'état récurrent en mémoire vive avant chaque morceau de 4 096 jetons, pour pouvoir annuler. Cette copie était jetée.

## Décision

- **Ces états sont gardés, comme repères de la conversation**, à 256 jetons au moins l'un de l'autre. La fin du prompt précédent en devient un aussi.
- **Un prompt repart du dernier repère qu'il partage**, dans la conversation vivante ou dans une conversation quittée. Les caches d'attention sont coupés à cet endroit.
- **Au plus huit repères, et le quart de la mémoire de `keptMiB`.** Sans place, celui qui est le plus proche de ses voisins part : ceux qui restent sont répartis sur la conversation.
- Une conversation quittée emporte ses repères, sans copie. Si la place manque, ils partent avant les conversations. `keptMiB` à 0 retire tout.

## Mesures

Radeon AI PRO R9700, Mistral 5 Nano, API compatible OpenAI, réglages par défaut, une course. Délai avant le premier jeton :

| Demande | Avant | Après |
|---|---:|---:|
| Document de 11 439 jetons, jamais lu | 5,90 s | 5,93 s |
| Même document, autre consigne à la fin | 5,47 s | 1,74 s |
| Retour à la conversation, dernière question changée | 5,45 s | 0,18 s |

Les réponses sont les mêmes que celles d'une lecture entière. La question refaite et les tours suivants gardent leur délai.

## Alternatives écartées

- **Un repère tous les 256 jetons** : la carte lit 4 096 jetons d'un coup, la couper plus souvent ralentirait toutes les lectures.
- **Garder les huit derniers** : un long document n'aurait plus de repère à son début.

## Conséquences

- Un repère de Nano prend environ 30 Mio : la conversation vivante peut en tenir 240 de plus.
- Ce qui suit le dernier repère partagé est relu, jusqu'à 4 096 jetons et un peu plus.
- Un prompt arrêté pendant sa lecture laisse ses repères. Ils servent si la même demande revient, et sont oubliés dès qu'une autre suite est lue à leur place.
