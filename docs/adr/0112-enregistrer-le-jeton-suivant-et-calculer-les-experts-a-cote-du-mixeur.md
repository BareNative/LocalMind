# 0112. Enregistrer le programme du jeton suivant pendant le calcul, et calculer les experts à côté du mixeur

- **Statut** : proposée
- **Date** : 2026-12-28
- **Tickets et PR liés** : #408 ; prolonge les ADR 0093 et 0102

## Contexte

Quand la carte lit dans l'arène les experts qu'elle n'a pas (ADR 0101), un jeton est un seul programme. Sur les 33,6 ms d'un jeton, elle en calcule 27,5 ; le reste est à l'hôte ou à la
tête. Deux pertes restaient :

- **l'enregistrement** : environ 1 ms par jeton, pendant lequel la carte attend. L'ADR 0093 le cache quand un programme s'arrête, ce qui n'arrive presque plus ;
- **l'ordre des étapes** : les produits des experts, le mixeur et l'expert partagé d'un bloc ne dépendent pas les uns des autres, mais passaient l'un après l'autre, avec une barrière entre
  toutes leurs étapes.

## Décision

- **Entre deux routeurs, les étapes vont par vagues.** Chaque passe d'une étape part avec la première vague où tout ce qu'elle attend est terminé, d'après les plages que les étapes
  déclarent (ADR 0052). Cela ne vaut que pour les programmes qui peuvent s'arrêter, ceux des jetons générés. Les calculs et leurs bits sont les mêmes.
- **Le programme du jeton suivant est enregistré pendant que la carte calcule le courant.** Il ne dépend pas du jeton, seulement de sa position : les données ne sont lues qu'à l'envoi.
- **Il ne sert que si la conversation en est là où il a été prévu** : autant de lignes dans chaque cache d'attention, toutes sur la carte, hors lecture d'un prompt. Sinon, il est
  laissé de côté et le jeton enregistre le sien.
- **Le drafter, la vue des calculs et les routes imposées gardent l'enregistrement au moment de l'envoi.** Les programmes des passes du drafter vont par vagues eux aussi.

## Mesures

Mistral 5 Nano, Radeon AI PRO R9700, Vulkan, `--vram 26 --expert-ram 26`, prompts de 2 077 jetons, 256 jetons à température 0, en jetons/s. Deux courses de chaque, en alternance ; le texte est
le même.

| Texte | Avant | Après |
|---|---:|---:|
| Français | 30,3 ; 30,2 | 32,0 ; 31,9 |
| Prose | 30,8 ; 30,9 | 32,4 ; 32,6 |
| Code | 30,5 ; 30,5 | 31,7 ; 32,2 |
| Ensemble | 30,5 ; 30,5 | 32,0 ; 32,2 |

Avec le drafter, où seules les vagues jouent : 33,2 (une course), contre 32,2 et 32,3 dans la série de l'ADR 0111.

Sur un prototype, une course de 128 jetons chacune :

| | Temps de la carte par jeton | Enregistrement par jeton |
|---|---:|---:|
| Étapes l'une après l'autre | 28,0 ms | 1,0 ms |
| Par vagues | 26,2 ms | 2,2 ms |

Trouver les vagues coûte donc presque ce qu'elles rapportent : les deux décisions n'ont d'intérêt qu'ensemble.

## Alternatives écartées

- **Faire coïncider les produits des experts avec les plus gros produits du mixeur**, en retardant ceux-ci d'une vague : 26,7 à 26,8 ms sur la carte, pas mieux (une course).
- **Rejouer les commandes d'un jeton à l'autre** : l'ADR 0093 l'a mesuré plus lent.

## Conséquences

- Deux étapes d'une même vague se partagent la carte : leur temps ne se sépare plus. Il compte pour la partie de la première étape de la vague. Les temps par partie d'un jeton généré sont donc
  indicatifs, seule leur somme est exacte.
- Une étape qui déclare mal ce qu'elle touche donnait une barrière de moins ; elle peut maintenant changer l'ordre. L'enregistrement refuse déjà un accès hors des plages déclarées.
- Le programme préparé pour un jeton qui ne vient pas est perdu : une à deux millisecondes de processeur à la fin de chaque réponse.
- HIP, CUDA, Metal et Direct3D 12 gardent l'ordre des étapes, et enregistrent à l'envoi.
