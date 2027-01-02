# 0079. CUDA reste au choix de l'utilisateur, tant que le protocole ne l'a pas départagé de Vulkan

- **Statut** : remplacée par [0206](0206-piloter-les-cartes-nvidia-par-cuda-par-defaut.md)
- **Date** : 2026-12-23
- **Tickets et PR liés** : #201, #194, #208

## Contexte

Le backend CUDA calcule tout ce que calcule Vulkan sur une carte, avec le même écart au processeur (`docs/inference/cuda.md`). Il faut dire
s'il devient le chemin par défaut des cartes NVIDIA.

Le protocole (`docs/inference/mesures.md`) demande dix paires. Elles n'ont pas pu être menées à terme sur la seule machine d'essai, qui
servait à autre chose. Les courses isolées vont dans le sens de CUDA, mais leur dispersion dépasse l'écart observé.

## Décision

Vulkan reste le défaut. CUDA ne sert que quand l'utilisateur le demande (`--device-api cuda`), dans une construction qui l'inclut.

## Alternatives écartées

- **CUDA par défaut sur NVIDIA** : aucun verdict ne le soutient, une seule carte a été essayée, et le moteur entier n'a jamais tourné sous Linux.
- **Attendre le verdict pour livrer le backend** : il est exact, facultatif et a un repli testé ; il peut servir à qui veut l'essayer.

## Conséquences

Qui a une carte NVIDIA doit demander CUDA pour s'en servir. À revoir dès que les dix paires auront été courues sur une machine au
repos, puis avec une seconde carte et un Linux natif.
