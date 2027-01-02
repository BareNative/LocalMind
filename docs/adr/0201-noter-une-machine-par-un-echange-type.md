# 0201. Noter une machine par la vitesse d'un échange type

- **Statut** : proposée
- **Date** : 2027-01-01
- **Tickets et PR liés** : #600, #603 ; s'appuie sur l'échange type de l'[ADR 0032](0032-choisir-un-reglage-a-la-fois.md)

## Contexte

Le mode banc d'essai (#600) se présente comme un outil de mesure de performances : on en attend un score. Un score n'a de valeur que si l'on sait ce qu'il mesure et si deux scores se comparent.

## Décision

- **Le score est une vitesse mesurée.** L'échange type est celui sur lequel la recherche juge déjà : lire 1 000 jetons, en écrire 500. Avec les débits médians mesurés par `lm.bench` :

  `points = 100 000 / (1 000 / débit de lecture + 500 / débit d'écriture)`

  Un échange de 100 secondes vaut 1 000 points, un échange deux fois plus rapide en vaut 2 000. Le score n'a pas de maximum.
- **Deux scores se comparent** quand ils viennent du même modèle, des mêmes prompts et du même niveau de mesure. L'interface affiche le modèle avec le score.
- **Le podium** classe les configurations mesurées par ce temps. Il écarte la référence du processeur, ce qui a échoué ou a été abandonné après une course, et ce qui change les réponses : ces réglages sont proposés à part (ADR 0200). Deux configurations à moins de 2 % l'une de l'autre sont dites proches.
- **La configuration retenue par la recherche est signalée**, même si elle n'est pas la première : la recherche juge la lecture sur un long prompt quand la machine lit vite (ADR 0172), le podium sur les prompts du banc.

## Alternatives écartées

- **Un score composé** (processeur, mémoire, carte, disque, avec des poids) : les poids seraient arbitraires, et un meilleur score ne dirait pas que les réponses arrivent plus vite. Les débits des composants sont montrés à part, avec leur unité.
- **Un score relatif à une machine de référence** : il changerait avec chaque version de LocalMind mesurée sur cette machine.
- **La seule vitesse d'écriture** : sur un ordinateur portable, la lecture du prompt peut prendre presque la moitié de l'échange.

## Conséquences

- Le score change avec la version de LocalMind : c'est voulu, il mesure la machine avec le logiciel. Les résultats périmés le disent déjà.
- Un score élevé avec un petit modèle ne se compare pas à un score plus bas avec Mistral 5 Nano.
