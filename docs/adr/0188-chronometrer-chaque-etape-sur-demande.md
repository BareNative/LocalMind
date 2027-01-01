# 0188. Chronométrer chaque étape sur demande

- **Statut** : proposée
- **Date** : 2027-01-01
- **Tickets et PR liés** : #505, #403

## Contexte

Un programme Vulkan rendait son temps par grande partie (attention, experts, tête). Ce temps mêlait le calcul, les attentes derrière les barrières et ce que la carte fait entre deux lancements. Pour savoir ce que coûtait une étape, il fallait écrire un essai exprès à chaque fois : l'attention creuse a ainsi pris longtemps 1,23 ms sans que rien ne montre qu'elle attendait (#497).

## Décision

- **`LOCALMIND_STEP_TIMES=1` lit l'horloge de la carte avant et après chaque lancement**, et écrit un tableau par sorte de lancement à la fermeture du modèle. Son mode d'emploi est dans [mesures.md](../inference/mesures.md).
- **Le temps vide est attribué au lancement qui l'a fait attendre**, et le temps où plusieurs sortes tournent ensemble est compté à part : sans cela, des sommes de durées qui se recouvrent dépassent celle du programme.
- **Rien ne change sans la variable** : ni horloge, ni mémoire, ni commande de plus.
- Avec elle, les commandes ne sont plus gardées d'une passe à l'autre (ADR [0142](0142-garder-les-commandes-d-une-passe-a-l-autre.md)), puisque chaque lancement a sa place dans les horloges.

## Mesures

Radeon AI PRO R9700 (RADV, Mesa 26.2.4), Mistral 5 Nano, un prompt de 2 077 jetons, 200 jetons à température 0. Même réponse avec et sans les horloges ; 81,2 jetons/s avec, 91,5 sans, une course de chaque.

| Passe du tronc, en moyenne | ms |
|---|---:|
| Durée, horloges comprises | 15,7 |
| Carte sans rien à faire | 2,1 |
| dont avant un produit d'experts, surtout pour attendre la copie des absents | 1,3 |
| dont avant une normalisation RMS | 0,1 |
| Plusieurs sortes de lancements à la fois | 4,6 |

Aucune barrière ne coûte cher à elle seule : hors experts absents, le vide fait 0,8 ms, réparti sur une trentaine d'étapes. La tête lit ses poids à 607 Go/s, pour 546 mesurés sur un grand produit seul (#409). Les produits FP8 de 3 072 par 4 096, 428 à 493 Go/s, sont les seuls gros à rester en dessous ; 31 de chaque par passe, 30 à 35 µs chacun.

Un prompt de 11 439 jetons, lu en 5,6 s, avec d'autres travaux sur le processeur : 3,1 s de programmes du tronc et 2,0 s de programmes d'experts. Les plus longs, seuls sur la carte, sont l'attention creuse (0,48 s), la récurrence des mixeurs (0,40 s) et l'arrondi des activations des experts (0,25 s).

La Radeon 8060S reste à mesurer.

## Alternatives écartées

- **Un outil du fabricant** (RGP, pour AMD) : plus précis, mais il ne connaît ni les étapes du moteur, ni les poids qu'elles lisent, et chaque système a le sien.
- **Une option de la ligne de commande** : ce tableau sert à qui modifie un noyau, pas à qui utilise LocalMind. Une variable d'environnement se joint à celles qui servent déjà aux essais.

## Conséquences

- HIP, CUDA, Metal et Direct3D 12 n'ont pas ce rapport.
- Au-delà de 16 384 lancements dans un programme, les suivants ne sont pas chronométrés.
