# 0053. Suivre le travail asynchrone par des tickets par file, et retenir ce qu'il touche jusqu'à sa fin

- **Statut** : proposée
- **Date** : 2026-12-21
- **Tickets et PR liés** : #198, #194

## Contexte

Le moteur emprunte aujourd'hui des pointeurs hôte le temps d'un appel bloquant. Dès qu'un travail survit à l'appel qui l'a
lancé, il faut dire quand il est fini, qui possède ce qu'il touche, et ce qui arrive à ce qui en dépend quand il échoue,
quand on l'annule ou quand la carte disparaît.

## Décision

`lm.execution` tient cette comptabilité une fois pour tous les backends. Un ticket désigne une soumission : file, époque,
valeur croissante. Les liaisons sont des propriétaires partagés, retenus jusqu'à ce que le pilote déclare la fin, que le
demandeur garde ou non son ticket. Une file lance son travail dans l'ordre, une fois ses dépendances finies. Ce qui suit un
travail échoué ou annulé n'est jamais lancé. La perte de la carte fait échouer tout ce qui n'est pas fini, garde ce qu'il
touchait jusqu'à la destruction du contexte et change l'époque.

## Alternatives écartées

- `std::future` par soumission : ni ordre par file, ni propriété retenue, et un destructeur qui bloque.
- Les sémaphores Vulkan comme seule notion de fin : ils n'existent pas pour les lectures de fichiers ni pour le processeur.
- Un ordonnanceur à fils multiples : un seul fil soumet aujourd'hui ; rien ne mesure le gain d'un second.
- `std::execution` (C++26) : les trois compilateurs de la CI ne l'offrent pas (voir #207).

## Conséquences

Le périphérique Vulkan est le premier pilote : `Device::submit()` rend un ticket, `run()` est `wait(submit())`, et les
experts ont leur propre file. Il n'a qu'un tampon de commandes par file : lancer un travail attend le précédent. Les
résultats d'un programme ne sont écrits chez l'appelant que par `wait()`. Quatre programmes au plus gardent des résultats non attendus ; le suivant est refusé.

Un backend fournit un pilote : allouer, préparer, lancer, signaler la fin, attendre. L'ordonnanceur n'a qu'un fil. Il faudra
le revoir si les soumissions viennent de plusieurs fils.
