# 0171. Mesurer à partir de combien de jetons peser quatre têtes

- **Statut** : proposée
- **Date** : 2026-12-30
- **Tickets et PR liés** : #493 ; complète l'ADR [0166](0166-calculer-l-attention-eparse-par-quatre-tetes.md), applique l'ADR [0170](0170-choisir-chaque-optimisation-selon-le-materiel.md)

## Contexte

L'attention éparse d'un prompt décode ses valeurs pour quatre têtes à la fois à partir de 32 jetons côte à côte. Ce seuil venait d'une seule carte et valait pour toutes. Il dépend du nombre de groupes de travail qu'il faut pour occuper la carte : une plus petite pourrait gagner dès 8 jetons, une plus grande seulement au-delà de 64.

## Décision

- **Au chargement, le moteur chronomètre les deux voies** (`lm.trials`) sur 64 jetons, puis 32, 16 et 8, avec les tailles du modèle. Il s'arrête dès que quatre têtes ne gagnent plus, et retient le plus petit nombre où elles gagnent encore. Si elles perdent déjà à 64, elles ne servent jamais.
- `LOCALMIND_FOUR_HEADS_FROM` impose le seuil (0 : jamais). La description du moteur donne le seuil et les durées.
- Les bits sont les mêmes dans les deux voies : le choix est `identical`.
- Un backend qui n'a pas les deux voies n'est pas concerné ; c'est le cas de tous sauf Vulkan.

## Mesures

Radeon AI PRO R9700, Mistral 5 Nano, 2 048 positions, seize têtes, deux chargements :

| Jetons côte à côte | Quatre têtes (µs) | Une tête (µs) |
|---|---:|---:|
| 64 | 384 à 385 | 509 à 516 |
| 32 | 286 à 289 | 313 à 315 |
| 16 | 238 à 243 | 200 à 202 |

Le seuil retenu est 32, celui de l'ADR 0166. La lecture de trois prompts de 11 439 jetons ne change pas (5,6 s jusqu'au premier jeton, avant comme après), ni les réponses. Aucune autre carte n'a été essayée.

## Alternatives écartées

- **Garder 32 partout** : rien ne dit que ce soit juste ailleurs, et la mesure ne prend qu'une fraction de seconde.
- **Un réglage déclaré, choisi par `--optimise`** : la recherche automatique ne voit pas l'effet d'un tel seuil sur ses prompts de quelques centaines de jetons.

## Conséquences

Chaque chargement fait quelques dizaines de lancements de plus.
