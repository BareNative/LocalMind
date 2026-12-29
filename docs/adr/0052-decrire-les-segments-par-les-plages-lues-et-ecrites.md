# 0052. Décrire un segment par les plages que ses nœuds lisent et écrivent

- **Statut** : proposée
- **Date** : 2026-12-21
- **Tickets et PR liés** : #198, #194

## Contexte

L'[ADR 0037](0037-plan-execution.md) sépare le programme du modèle de son plan d'exécution. Un backend qui réordonne ou
recouvre des nœuds doit savoir ce que chacun touche. Aujourd'hui seule l'implémentation Vulkan le sait, pas à pas, pendant
qu'elle enregistre ses commandes : aucun autre code ne peut le vérifier ni le simuler.

## Décision

Nous décrivons un segment (`lm.segment`) par ses tampons, avec leur durée de vie, et ses nœuds dans l'ordre du modèle, avec
les plages d'octets que chacun lit et écrit, sa politique d'arrondi et les arêtes qu'aucune plage ne montre. Les dépendances
(lecture après écriture, écriture après lecture, écriture après écriture) se déduisent des plages. Un backend prend un
segment entier ou le refuse avec une raison : le repli se fait à la frontière des segments.

## Alternatives écartées

- Des arêtes écrites à la main par le moteur : une arête oubliée donne un résultat faux sur une carte et juste sur une autre.
- Un graphe de tenseurs typés avec formes et opérateurs : les noyaux existants prennent des plages d'une mémoire de travail ;
  les typer davantage ne changerait aucune décision prise aujourd'hui.
- Couper un segment au nœud refusé : le coût d'une copie entre deux mémoires à l'intérieur d'un bloc n'est pas mesuré.

## Conséquences

L'ordre du modèle reste la référence. Une plage déclarée trop large ajoute une barrière, une plage trop étroite est un défaut :
le backend doit vérifier que ses accès tiennent dans les plages déclarées.
