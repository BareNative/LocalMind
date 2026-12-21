# 0040. Enregistrer les routes, et rejouer les décisions de cache avec le code du moteur

- **Statut** : proposée
- **Date** : 2026-12-21
- **Tickets et PR liés** : #195, #174 ; complète l'ADR 0035

## Contexte

Comparer deux politiques de cache, deux placements ou deux façons de lire les experts demande la même suite de demandes.
Une génération libre ne la donne pas : avec un cache partiel sur la carte, elle dépend de ce que le cache contenait
(ADR 0035). La suite des experts choisis suffit à rejouer les caches, sans le modèle, sans la carte et sans le texte de la
conversation.

## Décision

- Le moteur enregistre, à la demande, les routes et les décisions des deux caches au format
  [`localmind.routes`](../inference/routes.md), sans prompt, ni id de jeton, ni poids.
- La politique du cache de la carte et le choix de l'emplacement cédé dans l'arène sortent du moteur vers un module pur,
  `lm.expertcache`, que le moteur et le rejeu appellent. Le rejeu ne les réécrit pas.
- Le hasard de ces choix se restaure par le **nombre de tirages** : la suite de `std::mt19937` est la même partout, son état
  textuel non.
- Un enregistrement fait sur une carte est versé dans `tests/data` : toute la CI le rejoue sans GPU, et un changement de
  politique s'y voit.

## Alternatives écartées

- **Enregistrer les prompts et régénérer** : le texte de l'utilisateur sortirait de la mémoire (ADR 0008), et la génération
  ne se reproduirait pas (ADR 0035).
- **Simuler la politique dans les tests** : deux écritures d'une même règle finissent par diverger.
- **Un format binaire** : quelques mégaoctets de texte pour une longue course se lisent avec les outils courants.

## Conséquences

- Un changement de politique de cache fait échouer le rejeu de l'enregistrement versé : il faut alors le refaire
  (`LOCALMIND_TEST_WRITE_ROUTES`) et dire pourquoi.
- Le rejeu de l'arène ne connaît pas l'avancement des lectures : il vaut pour un moteur qui les attend avant la demande
  suivante. Des lectures anticipées (#174) demanderont des événements de fin de lecture, donc une version 2.
