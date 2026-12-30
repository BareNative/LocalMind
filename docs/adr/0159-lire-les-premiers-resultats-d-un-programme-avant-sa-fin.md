# 0159. Lire les premiers résultats d'un programme avant sa fin

- **Statut** : proposée
- **Date** : 2026-12-29
- **Tickets et PR liés** : #403 ; complète les ADR [0137](0137-enregistrer-la-suite-d-un-bloc-pendant-le-precedent.md) et [0155](0155-lire-les-longs-prompts-par-blocs-de-4096-jetons.md)

## Contexte

À chaque bloc d'un prompt, la carte calcule les scores du routeur, puis attend que l'hôte ait choisi les experts et enregistré leur programme. Sur un prompt de 11 439 jetons, elle calcule pendant 8,5 s des 10,3 s de lecture. Or le routeur ne lit que l'entrée du bloc : il n'a pas besoin du mélangeur, qui passait pourtant avant lui.

L'hôte ne pouvait lire les résultats d'un programme qu'une fois celui-ci terminé, et un seul programme est en vol à la fois.

## Décision

- **Un programme peut avoir un jalon** (`Program::milestone()`). `Device::waitMilestone()` rend ce qui a été téléchargé avant lui pendant que la carte calcule la suite ; `wait()` reste dû et rend le reste.
- Vulkan le signale par un `VkEvent`, que l'hôte interroge. Les autres backends, un pilote sans événements et une mémoire partagée non cohérente attendent la fin du programme : le résultat est le même, sans le gain.
- **Dans un prompt, le routeur d'un bloc passe avant son mélangeur, et le jalon entre les deux.** L'hôte choisit les experts et prépare leur programme pendant que la carte calcule le mélangeur.

L'ordre des calculs change, pas les calculs : les réponses sont les mêmes.

## Mesures

Radeon AI PRO R9700, Ryzen 9 3900X, Mistral 5 Nano, `--run`, les deux versions en alternance.

| Prompt | Lecture avant (jetons/s) | Lecture après |
|---|---:|---:|
| Prose, 11 439 jetons | 1 123 | 1 164 |
| Code long | 1 140 | 1 182 |
| Prose, 2 077 jetons | 983 ; 988 | 1 031 ; 1 029 |
| Code, 2 077 jetons | 974 ; 989 | 1 031 ; 1 025 |

## Alternatives écartées

- **Deux programmes en vol** : il faudrait suivre les dépendances entre programmes, alors qu'elles sont déjà connues à l'intérieur d'un seul.
- **Couper le programme en deux envois** : la carte s'arrêterait entre les deux.

## Conséquences

- Un programme n'a qu'un jalon.
- Un événement ne s'attend pas : l'hôte dort 10 µs entre deux questions, et regarde aussi la barrière du programme, qu'un échec signale.
- Les appareils gardent un programme préparé de plus (`preparedPlaces` passe de 10 à 11).
