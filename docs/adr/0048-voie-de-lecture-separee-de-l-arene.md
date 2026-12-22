# 0048. Séparer la voie de lecture de l'arène des experts

- **Statut** : proposée
- **Date** : 2026-12-21
- **Tickets et PR liés** : #174, #232 ; complète l'ADR 0013

## Contexte

L'arène des experts mêlait deux choses : quel expert occupe quel emplacement, et comment ses octets arrivent (un pool de
fils en lectures directes). Comparer d'autres voies de lecture (#174) demande de changer la seconde sans la première, et
les cas de durée de vie (lecture encore en cours à l'abandon d'un consommateur, lecture tronquée, complétion tardive) ne se
provoquent pas à la demande sur un vrai disque.

## Décision

Une voie de lecture (`lm.reads`) reçoit des demandes (plage alignée d'un fichier, destination, octets nécessaires, ticket)
et rend **exactement une complétion** par demande, jamais depuis `submit`. Détruite, elle ne rend la main que quand plus
aucune destination n'est écrite. L'arène garde tout le reste : emplacements, jonction des demandes d'un même expert,
publication, reprise après un échec. Elle ignore une complétion dont le ticket n'est pas celui de la lecture en cours.

Le pool de fils reste la voie de référence et le défaut. Les tests de durée de vie utilisent une voie simulée.

Le reste du contrat de l'ADR 0037 (priorité, échéance, prérequis, identité du checkpoint dans la demande) n'est pas
introduit : aucun consommateur ne s'en sert, et une arène appartient à un seul modèle chargé.

## Alternatives écartées

- **Une interface bloquante par fil** (`read(...)`) : elle convient au pool, mais pas à une file qui garde plusieurs
  lectures en vol depuis un seul fil (`io_uring`, ports de complétion).
- **Des `future` par lecture** : une allocation par lecture, et l'arène attend déjà sur ses emplacements.

## Conséquences

Une voie nouvelle n'a ni à connaître l'arène ni à la répéter. Les octets lus sont les mêmes par construction de la demande,
et se vérifient contre le pool (ADR 0004).
