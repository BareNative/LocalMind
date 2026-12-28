# 0130. Ajouter trente questions au travail figé

- **Statut** : proposée
- **Date** : 2026-12-28
- **Tickets et PR liés** : #424 ; complète les ADR [0103](0103-des-marges-de-qualite-avant-les-mesures-de-vitesse.md) et [0106](0106-aussi-bon-que-strata.md)

## Contexte

Trente textes ne départagent pas toujours deux moteurs aussi justes l'un que l'autre. Le 28 décembre, un chemin au regret moyen plus bas que celui de Strata est resté `undecided` : le haut de son
intervalle dépassait la marge de 0,0002 nat ([ADR 0128](0128-calculer-les-experts-d-un-prompt-par-les-matrices-cooperatives.md)). HIP l'avait été de peu la veille. Élargir la marge après coup ôterait tout sens au verdict.

## Décision

- **La version 2 du travail ajoute 30 questions**, dix par famille, aux 24 premières. Les six prompts, les 24 questions, les marges et les réglages ne changent pas : le fichier porte l'empreinte de la version 1, et
  les outils la recalculent à partir de lui.
- **Les questions ont été écrites, et leurs réponses vérifiées, avant qu'un seul moteur les lise.** Aucune n'en sera retirée au vu des résultats.
- **Ce qui a déjà été jugé reste valable** : `engine_pairs.py quality --earlier` reprend les 30 premiers textes si les moteurs, le modèle et les réglages du juge et ces textes sont les mêmes, et refuse sinon.
  Deux versions du programme ne sont le même juge que si elles donnent les mêmes chiffres : le second relit donc, avec les nouvelles réponses, quelques-unes des premières (`answers --control`), et l'outil veut leurs chiffres identiques au bit près,
  dans chaque famille. Celles d'un seul des deux moteurs suffisent : le juge ne sait pas de qui est la réponse qu'il lit.
- **Un seul examen** : le verdict sur les 60 textes, avec les marges de l'ADR 0106, est celui qui compte, quel qu'il soit. On n'ajoute pas de textes une seconde fois pour ce chemin.

## Alternatives écartées

- **Relever la marge** ou **retirer `french-6`**, qui pèse un quart du regret : ce serait choisir la règle après le résultat.
- **Rejuger les 60 textes** : les six longs prompts demandent à eux seuls environ trois quarts d'heure par moteur au processeur, pour redonner les mêmes chiffres.
- **Prendre les questions d'un banc public** : le modèle a pu les lire.

## Conséquences

- L'ajout a été décidé après un premier verdict indécis. Deux examens laissent un peu plus de place au hasard qu'un seul ; c'est la raison de la dernière règle.
- Les questions sont courtes : elles pèsent moins dans le regret que les prompts, et ne disent rien des longs textes.
- Un verdict rendu sur la version 1 se relit toujours avec elle.
