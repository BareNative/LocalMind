# 0070. HIP reste au choix de l'utilisateur, et Vulkan le défaut sur les cartes AMD

- **Statut** : proposée
- **Date** : 2026-12-22
- **Tickets et PR liés** : #202, #291, #208

## Contexte

Le backend HIP calcule tout ce que calcule Vulkan sur une carte. Il fallait dire s'il devient le chemin par défaut des cartes
AMD. Le protocole (`docs/inference/mesures.md`) fixe d'avance la métrique principale, l'écart médian entre jetons, et des
garde-fous. Sur une Radeon AI PRO R9700, en dix paires (`docs/inference/hip.md`) :

- **Ministral 8B**, dense : verdict `adopt`. HIP divise l'écart médian par 2,4 et écrit les mêmes jetons.
- **Mistral 5 Nano** : verdict `reject`. HIP remet 52 % de jetons en plus par seconde et réduit l'écart médian de 7 %, mais allonge
  le 95e centile de 11 %, pour un garde-fou à 5 %.

Une seule carte, d'une seule famille, a été essayée.

## Décision

Vulkan reste le défaut. HIP ne sert que quand l'utilisateur le demande (`--device-api hip`), dans une construction qui l'inclut.
La documentation dit ce qu'il apporte à chacun des deux modèles mesurés.

## Alternatives écartées

- **HIP par défaut sur AMD** : le protocole le rejette pour Mistral 5 Nano, et les autres familles de cartes n'ont rien exécuté.
- **HIP par défaut pour les seuls modèles denses en BF16** : le protocole l'adopte sur le modèle et la carte mesurés. Choisir le
  backend selon le modèle et la carte revient au choix automatique (#208), qui demande plus qu'une carte et un modèle.
- **Écarter le garde-fou, puisque le débit augmente de moitié** : le protocole est fixé avant les courses pour ne pas être
  ajusté à leur résultat.

## Conséquences

Qui a une carte RDNA 4 et un modèle dense gagne à demander HIP, et doit le savoir pour le faire. Un second jeu de noyaux est à tenir
en accord avec les shaders ; les scénarios de référence tournent sur les deux.

À revoir quand la cause des écarts longs sur Nano sera connue, quand une autre famille de cartes aura été mesurée, ou si les
shaders Vulkan sont redécoupés.
