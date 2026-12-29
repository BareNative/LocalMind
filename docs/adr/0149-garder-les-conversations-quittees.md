# 0149. Garder les conversations quittées

- **Statut** : proposée
- **Date** : 2026-12-29
- **Tickets et PR liés** : #9, #493

## Contexte

Le moteur n'a qu'un état vivant. Le tour suivant d'une conversation repart de là, sans relire le prompt. Mais une autre demande entre deux tours, comme le titre qu'une interface fait écrire ou un second agent, effaçait cet état : la conversation était relue en entier au retour, 6,6 s pour 7 282 jetons. Seul le préambule commun (consignes, outils) était gardé.

## Décision

- **Quand une autre conversation remplace la vivante, l'état de la première à son dernier prompt est gardé en mémoire vive.** Il y est déjà, comme point de reprise : rien ne revient de la carte.
- **Un prompt repart de l'état gardé le plus long dont il est la suite.** Un nouveau tour remplace les précédents de la même conversation.
- **Pas sous 256 jetons** : les relire prend quelques dixièmes de seconde, et des titres chasseraient le reste.
- **Au plus 1 Gio, et le quart de la mémoire libre** ; la plus anciennement utilisée part d'abord. Le réglage `keptMiB` (`--kept-conversations`) change la première borne ; 0 rend l'ancien comportement.

## Mesures

Radeon AI PRO R9700, Mistral 5 Nano, API compatible OpenAI, moteurs de copie, une course par version. Délai avant le premier jeton :

| Demande | Avant | Après |
|---|---:|---:|
| Deuxième tour, 7 264 jetons | 0,26 s | 0,21 s |
| Autre conversation, 22 jetons | 0,32 s | 0,34 s |
| Retour à la première, 7 282 jetons | 6,63 s | 0,25 s |

Une conversation de Nano prend environ 30 Mio, plus 6 Kio par jeton : 70 Mio à 7 000 jetons, de l'ordre de 600 Mio à 100 000.

## Alternatives écartées

- **Garder l'état après la réponse** : le format du dialogue retire le raisonnement de l'historique, donc le tour suivant n'en est pas la suite.
- **Écrire les états sur le disque** : utile pour survivre à un redémarrage, mais à décider à part, car une conversation serait alors écrite en clair.
- **Garder ces états sur la carte** : ils prendraient la place d'experts, et leur retour par le bus est déjà court.

## Conséquences

- Le plan de placement ne compte pas cette mémoire ; la borne du quart de la mémoire libre en tient lieu.
- Le moteur dense n'en profite pas.
- Un `reset` oublie tout, comme avant.
- Quand la vue qui montre les calculs du modèle est ouverte, une conversation gardée est relue : ses mesures ne sont pas gardées.
