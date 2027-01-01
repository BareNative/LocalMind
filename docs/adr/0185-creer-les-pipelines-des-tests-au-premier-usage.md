# 0185. Créer les pipelines des tests à leur premier usage

- **Statut** : proposée
- **Date** : 2027-01-01
- **Tickets et PR liés** : #575

## Contexte

Depuis l'ADR 0129, le job macOS passe encore une dizaine de minutes dans ses tests sur les runners de GitHub, contre moins de trois
sur un Mac M2. L'écart vient de scénarios du GPU.

Un périphérique Vulkan crée tous ses pipelines à l'ouverture, environ 130 : chaque shader, avec ses constantes, et sa variante qui
s'arrête au drapeau d'un programme. Mesuré le 2027-01-01 sur un runner `macos-26` (M1 virtuel), un scénario à la fois :

| Scénario | Durée | dont création des pipelines | Créés | Utilisés |
| --- | --- | --- | --- | --- |
| The products are those of the CPU whatever the rows a workgroup computes | 273 s | 246 s | 4324 | 160 |
| A GPU that computes the experts its cache lacks gives the same tokens… | 54 s | 51 s | 1848 | 23 |
| A dense model split between the device and the CPU… | 29 s | 24 s | 896 | 12 |
| Experts grouped by token in a GPU program… | 27 s | 26 s | 1056 | 31 |
| Vulkan products against the CPU | 10 s | 10 s | 392 | 10 |

Sur le M2, le premier scénario prend 7 s, dont 3,4 s de création.

## Décision

- **`LOCALMIND_LATE_PIPELINES=1` laisse chaque pipeline à son premier usage.** CTest et `test-lavapipe.sh` le donnent à chaque scénario.
  Le moment où un pipeline est créé ne change aucun résultat.
- **L'application crée toujours tout à l'ouverture.** Elle chronomètre plusieurs de ses choix au chargement (ADR 0076, 0182) : une
  création pendant une mesure la fausserait, et la première réponse attendrait les autres.
- **Les pipelines à sous-groupes complets (matrices coopératives, récurrence étalée) sont toujours créés d'un coup** : le pilote peut
  les refuser, et la réponse décide de ce que le périphérique annonce.
- **Un scénario ouvre ses adaptateurs des deux façons** : tout prêt, aucun produit ne crée de pipeline ; au premier usage, seuls ceux
  qui servent sont créés. Les deux donnent les produits du processeur.

Aucun scénario ni contrôle n'est retiré.

## Alternatives écartées

- **Un `VkPipelineCache`** : il appartient à un `VkDevice`, et ne passe d'une ouverture à l'autre que recopié. Essayé ainsi sur le
  runner, il ne change rien à quatre de ces cinq scénarios, et le premier prend encore 195 s.
- **Le premier usage dans l'application aussi** : voir la décision. Sur le M2, ouvrir la carte y coûte moins de 0,1 s.
- **Garder un périphérique ouvert entre deux usages d'un scénario** : les scénarios vérifient justement des ouvertures différentes.

## Conséquences

- Un shader qu'aucun scénario n'exécute n'est plus créé que par le scénario qui ouvre tout.
- Un scénario lancé seul par `localmind_tests --exact` ouvre sa carte comme l'application, sauf si la variable est donnée.
- Un pipeline que le pilote refuse échoue, dans les tests, au premier usage et non à l'ouverture.
