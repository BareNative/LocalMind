# 0054. Publier l'état d'une session quand chaque propriétaire a fini, et garder les emplacements lus

- **Statut** : proposée
- **Date** : 2026-12-21
- **Tickets et PR liés** : #198, #194, ADR 0009

## Contexte

Avec plusieurs files ou plusieurs cartes, la fin d'un calcul et la validation de ses jetons sont deux moments distincts. Une
requête annulée ne doit pas laisser à la suivante un état à moitié écrit, et un expert en cours de lecture ne doit pas être
écrasé par le suivant.

## Décision

`lm.session` publie une position seulement quand chaque travail de la proposition est fini et que, si tous les jetons ne sont
pas gardés, chaque propriétaire a restauré son état ([ADR 0009](0009-annuler-les-tokens-refuses-par-copie-des-memoires.md)).
Aucune autre requête ne commence avant. Un travail échoué restaure l'état publié ; une restauration échouée le déclare cassé
jusqu'à sa reconstruction. Un emplacement porte une génération et les tickets qui le remplissent et le lisent : il n'est
redonné qu'une fois ces tickets finis, et une poignée ancienne est refusée.

## Alternatives écartées

- Publier par propriétaire, au fil des fins : deux cartes en désaccord sur la position après un échec de l'une.
- Des barrières globales à chaque jeton : elles suppriment le recouvrement qu'on cherche à mesurer (#199).

## Conséquences

Le moteur d'aujourd'hui, qui attend chaque programme, satisfait ces règles sans les utiliser. Elles deviennent nécessaires dès
qu'un travail reste en vol d'un jeton à l'autre.
