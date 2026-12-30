# 0160. Calculer les scores dans le programme de la passe

- **Statut** : proposée
- **Date** : 2026-12-29
- **Tickets et PR liés** : #403 ; s'appuie sur l'ADR [0159](0159-lire-les-premiers-resultats-d-un-programme-avant-sa-fin.md) et complète l'ADR [0119](0119-faire-les-comptes-pendant-que-la-carte-calcule.md)

## Contexte

À la fin de chaque passe du drafter, l'hôte lisait les flux des jetons, les normait, puis renvoyait à la carte un second programme : le produit par la tête du modèle, qui dure 1,3 à 1,4 ms. La carte s'arrêtait entre les deux, environ 0,1 ms par passe.

## Décision

- **La passe calcule elle-même ses scores**, à partir des flux restés sur la carte. Un jalon précède ce calcul : l'hôte fait toujours les comptes de la passe pendant ce temps.
- Ces scores ont les bits de l'ancien chemin. Il sert encore sans drafter sur la carte, sans normes exactes, ou quand la mémoire de travail est trop petite.
- Une passe arrêtée par un expert absent est attendue jusqu'au bout, puis reprise comme avant.

## Mesures

Radeon AI PRO R9700, Ryzen 9 3900X, Mistral 5 Nano, `--run`, 700 jetons, prompts de 2 077 jetons, en alternance. Les textes sont les mêmes.

| Prompt | Avant (jetons/s) | Après |
|---|---:|---:|
| Prose | 81,4 ; 85,2 ; 83,7 | 84,1 ; 85,2 ; 85,6 |
| Code | 84,1 ; 85,2 ; 85,7 | 84,2 ; 86,0 ; 85,1 |
| Français | 92,3 | 92,7 |

Le gain, moins de 1 % en moyenne, est du même ordre que l'écart entre deux courses.

## Alternatives écartées

- **Envoyer le second programme sans attendre la fin de la passe** : un seul programme est en vol à la fois. L'hôte restait bloqué, ne préparait plus les passes suivantes, et la génération perdait 5 %.

## Conséquences

- `headSeconds` compte l'attente de l'hôte pour ces scores, comme avant.
