# 0158. Écrire les lignes du drafter avec la proposition suivante

- **Statut** : proposée
- **Date** : 2026-12-29
- **Tickets et PR liés** : #403 ; complète les ADR [0111](0111-ne-proposer-que-ce-qui-sera-sans-doute-accepte.md) et [0131](0131-ecrire-le-cache-du-drafter-a-la-fin-du-prompt-sur-la-carte.md)

## Contexte

Après chaque passe, le cache d'attention du drafter reçoit une ligne par jeton lu. L'hôte envoyait pour cela deux programmes à la carte et attendait la fin de chacun : environ 100 ms sur 3,6 s de génération. Il le faisait avant de savoir quels jetons le tronc gardait, donc aussi pour ceux qu'il refusait.

## Décision

- **Les lignes d'une passe attendent la proposition suivante**, qui les calcule au début de son programme. Seule leur entrée, déjà jointe et normée, est gardée par l'hôte.
- **Un retour en arrière raccourcit cette attente** : les lignes des jetons refusés ne sont jamais calculées.
- **Tout ce qui lit ce cache autrement les fait calculer d'abord** : la copie d'une conversation, un prompt, un jeton lu seul, un drafter hors de la carte.
- Sans les normes exactes sur la carte, ou au-delà de sept lignes, l'ancien chemin sert toujours.

## Mesures

Radeon AI PRO R9700, Mistral 5 Nano, `--run`, 700 jetons, prompts de 2 077 jetons, en alternance. Les textes sont les mêmes.

| Prompt | Avant (jetons/s) | Après |
|---|---:|---:|
| Prose | 83,9 ; 84,2 | 85,5 ; 84,5 |
| Code | 83,5 | 85,8 |
| Français | 92,8 | 93,7 |

## Alternatives écartées

- **Seulement réunir les deux programmes en un** : il resterait une attente par passe, et le calcul des lignes refusées.

## Conséquences

- Le cache du drafter peut avoir quelques lignes de retard sur le tronc : un nouveau code qui le lit doit appeler `drafterSettle()`.
- Mesuré sur une seule carte.
