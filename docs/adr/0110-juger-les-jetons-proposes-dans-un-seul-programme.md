# 0110. Juger les jetons proposés dans un seul programme, qui lit les poids une fois

- **Statut** : proposée
- **Date** : 2026-12-27
- **Tickets et PR liés** : #408 ; remplace la passe « couche par couche » de l'[ADR 0025](0025-mtp-quand-la-carte-ne-garde-qu-une-partie-des-experts.md) quand la carte
  lit l'arène, et complète les ADR [0036](0036-mtp-sur-gpu-mesures-et-seuil.md) et [0085](0085-mtp-sur-gpu-remesuree.md)

## Contexte

Une passe de vérification allait couche par couche, avec un aller-retour par la mémoire centrale à chacune : 66 ms pour deux jetons, contre 32 ms pour un jeton seul. La
prédiction multi-jetons faisait tomber la génération de 31 à 22 jetons/s. Son arithmétique n'était pas non plus celle d'un jeton seul : le texte pouvait différer.

## Décision

- **Les jetons d'une passe traversent tous les blocs dans un seul programme**, quand la carte a tous les experts à portée, dans son cache ou dans l'arène. S'il en manque un, le
  programme s'arrête, l'hôte apporte ensemble ceux des jetons déjà routés, et un autre reprend à ce bloc.
- **Un produit de deux à quatre vecteurs lit la matrice une fois** : les noyaux de matrice prennent jusqu'à quatre vecteurs dans un groupe. La tête du modèle aussi.
- **Chaque jeton garde les bits qu'il a seul.** Le journal reçoit les états GDP après chacun, donc une passe se reprend à n'importe quelle position.
- **Sans arène ni cache complet, la passe reste couche par couche**, comme avec une trace de routes imposée ou l'affichage de ce que lit le modèle.
- **Le planificateur ne charge toujours pas le drafter à côté d'une carte**, et une carte qui ne tient pas tous les experts ne juge toujours qu'une proposition.

## Mesures

Radeon AI PRO R9700, `--vram 26 --expert-ram 26`, 256 jetons à température 0, une proposition par passe, une course par ligne. Le texte est le même avec et sans drafter.

| Texte | Sans, jetons/s | Avec, jetons/s | Jetons par passe | Passe | Brouillon |
|---|---:|---:|---:|---:|---:|
| Français | 31,0 | 32,5 | 1,73 | 47,0 ms | 6,1 ms |
| Prose | 31,1 | 28,6 | 1,53 | 45,7 ms | 7,9 ms |
| Code | 31,0 | 29,0 | 1,61 | 47,3 ms | 8,3 ms |

Sur le texte français, le programme unique ramène la passe de 66 à 53 ms, la lecture unique du tronc à 50 et celle de la tête à 47.

## Alternatives écartées

- **Un programme par jeton** : il lit chaque matrice autant de fois que de jetons, et s'arrête pour chacun.
- **Partager les experts routés entre les jetons** : deux jetons voisins en demandent 83 % de distincts, et ce partage n'éviterait que 5 à 8 % des lectures par le lien.
- **Charger le drafter par défaut** : il ne gagne que sur un texte des trois.

## Conséquences

- La mémoire de travail d'un moteur qui a le drafter porte quatre jetons, prise au cache d'experts.
- Le seuil est proche : à 1,5 jeton par passe, passe et brouillon doivent tenir ensemble en 48 ms, et en prennent 54 à 56. Le brouillon calcule encore ses experts sur le
  processeur (environ 4 ms), et les experts du tronc prennent environ 20 ms de la passe.
