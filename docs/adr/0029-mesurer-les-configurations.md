# 0029. Mesurer les configurations en génération gloutonne, depuis le même état des caches

- **Statut** : proposée
- **Date** : 2026-12-20
- **Tickets et PR liés** : #87, #89

## Contexte

Le mode benchmark compare des configurations de réglages (ADR 0028) sur la machine de l'utilisateur. Une comparaison n'a de sens
que si l'écart vient de la configuration : le cache d'experts, rempli par les lectures précédentes, l'arène, le hasard des
remplacements et celui de l'échantillonnage changent la vitesse d'une course à l'autre.

## Décision

- Un jeu fixe de prompts (français, code, raisonnement, allemand, espagnol, long), numéroté : il ne change pas sans changer de
  numéro. Deux niveaux, `quick` et `thorough`, dont la durée est annoncée d'après le plan de placement comme une **estimation**.
- Génération **gloutonne**, chaque prompt comme sa propre conversation.
- Avant chaque course, `Engine::restartCaches()` remet les caches d'experts dans l'état d'un chargement (profil compris), et le
  tirage des remplacements repart de sa graine. Une course d'échauffement précède les courses mesurées, pour les fréquences du
  processeur et de la carte et le cache disque du système.
- Chaque chiffre est la **médiane** des courses, donnée avec la plus petite et la plus grande. Deux configurations dont les
  intervalles se recouvrent ne sont pas départagées.
- La première configuration est la référence (CPU, sans prédiction multi-tokens, arithmétique de l'entraînement) : les
  identifiants des tokens des autres lui sont comparés et la première divergence de chaque prompt est signalée.
- Le moteur est gardé tant que seuls changent des réglages qui agissent sans rechargement.
- La mémoire est celle du processus (pages de fichiers projetés comprises), échantillonnée dix fois par seconde, et la mémoire
  que le moteur a allouée sur la carte.

## Alternatives écartées

- **Mesurer la dernière conversation de l'utilisateur** : rien ne serait comparable d'une fois à l'autre.
- **La moyenne et l'écart type** : sur trois courses, une perturbation déplace la moyenne ; la médiane et les extrêmes disent la
  même chose sans supposer de loi.
- **Recharger le modèle avant chaque course** : le même état, mais des dizaines de secondes par course.
- **Vider le cache disque du système** : il faut des droits que LocalMind n'a pas.

## Conséquences

Un benchmark met de côté le modèle chargé et refuse les requêtes pendant qu'il court. Ses courses ne sont pas comptées dans le
profil d'usage des experts. Sur une machine qui fait autre chose, les intervalles s'élargissent et moins de configurations sont
départagées.
