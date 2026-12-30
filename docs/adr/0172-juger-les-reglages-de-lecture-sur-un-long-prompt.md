# 0172. Juger les réglages de lecture sur un long prompt

- **Statut** : proposée
- **Date** : 2026-12-30
- **Tickets et PR liés** : #493 ; applique l'ADR [0170](0170-choisir-chaque-optimisation-selon-le-materiel.md)

## Contexte

La recherche automatique (`--benchmark --optimise`) juge chaque réglage sur les prompts du banc, dont le plus long du niveau rapide fait quelques centaines de jetons. Un changement qui ralentissait de 17 % la lecture de 11 439 jetons n'y bougeait que de 2,6 %, pour un seuil de 2 % (#493). Le lot de lecture (`promptChunk`), qui vaut 4 096 jetons sur la carte, ne peut pas s'y montrer : un prompt plus court que le lot n'en voit rien.

## Décision

- **Un réglage qui n'agit que sur la lecture est jugé sur un prompt d'environ quatre secondes de lecture**, de 8 000 jetons au plus et de la moitié du contexte. La longueur part de la vitesse des prompts courts, puis se règle sur celle qu'il montre : ils sont lus bien plus lentement.
- **Une machine qui lit moins de 1 000 jetons dans ce temps garde les prompts du banc.** Son lot est petit, et un long prompt y prendrait des minutes.
- **Le texte est tiré des mots des prompts du banc**, par un générateur à nous : le même partout, sans répéter un passage, ce qui demanderait toujours les mêmes experts.
- **Une valeur retenue est remesurée sur les prompts courts**, et abandonnée s'ils y perdent : le réglage vaut pour tous.
- **Une lecture trop longue s'arrête** dès qu'elle dépasse de 25 % la plus lente de la valeur en place.
- Les lots de 1 024 et de 2 048 jetons s'ajoutent à ceux de 8 et de 128 que la recherche essayait.

## Mesures

Radeon AI PRO R9700, Mistral 5 Nano, recherche du seul lot de lecture, les autres réglages imposés (experts lancés après le mélangeur) : 3 min 36 s, chargement compris. Les prompts du banc, 351 jetons en tout, y sont lus à environ 340 jetons/s ; le long prompt, de 6 528 jetons, à 1 961.

| Lot | Lecture du long prompt (jetons/s) | Retenu |
|---|---:|---|
| 4 096 (en place) | 1 961 | oui |
| 2 048 | 1 747 | non : 11 % de moins |
| 1 024, 128 et 8 | moins de 1 508 | non : courses arrêtées |

Les réponses sont les mêmes avec 2 048 et 4 096. De vrais textes sont lus à une vitesse voisine sur cette carte, environ 1 920 à 2 080 jetons/s de 2 141 à 11 806 jetons, avec les réglages par défaut. Aucune autre machine n'a été essayée.

## Alternatives écartées

- **Ajouter un long prompt aux niveaux du banc** : tous les réglages le paieraient, à chaque course, et les anciens enregistrements ne se compareraient plus aux nouveaux.
- **Répéter un passage jusqu'à la longueur voulue** : les experts seraient déjà sur la carte, et la lecture paraîtrait plus rapide qu'elle n'est.
- **Embarquer un vrai texte long** : plusieurs dizaines de Kio de plus dans l'exécutable, pour une vitesse.

## Conséquences

Les longues courses ne sont pas dans la liste des configurations mesurées, qui se comparent entre elles sur les mêmes prompts. Elles sont dans les effets de chaque réglage, avec leur nombre de jetons et leur vitesse. Pour une course arrêtée, cette vitesse est un maximum, et la raison le dit.
