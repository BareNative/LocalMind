# 0037. Séparer le programme du modèle de son plan d’exécution

- **Statut** : proposée
- **Date** : 2026-12-21
- **Tickets et PR liés** : aucun à ce stade

## Contexte

Le planificateur sélectionne une carte par sa mémoire avant d’évaluer le placement. Le moteur adresse ensuite un indice Vulkan. Le programme décrit déjà des opérations enchaînées mais emprunte les pointeurs hôte jusqu’au retour de run. Les experts ont une soumission séparée. Les ADR 0035 et 0036 montrent que l’affectation des experts affecte les résultats numériques et que le débit d’un noyau isolé prédit mal celui du modèle.

## Décision

Nous proposons de conserver le programme du modèle et de produire un plan explicite par machine et par régime de charge. Il fixe les propriétaires des états, les segments exécutables, les transferts et les dépendances. Chaque backend annonce les segments acceptés avec leurs contraintes numériques et mémoire. Un ticket délimite la durée d’utilisation des ressources. Le chemin synchrone demeure disponible.

## Alternatives écartées

- Dupliquer les moteurs par SDK disperserait les règles de routage, d’arrondi et de restauration.
- Traduire chaque opération indépendamment masquerait le coût des allers-retours entre deux segments.
- Additionner les mémoires visibles compterait plusieurs fois certains tas partagés et ignorerait les liaisons.

## Conséquences

La découverte et la validation deviennent plus complexes. Il faut tester les durées de vie et conserver une trace des plans pour reproduire une divergence. Le premier adaptateur est Vulkan. Les autres restent facultatifs et soumis à mesure. Cette proposition conserve la référence CPU et ne décide aucune nouvelle dépendance.

Voir l’[étude](../inference/README.md), le [contrat](../inference/api.md) et les [conditions de déploiement](../inference/evolution.md).
