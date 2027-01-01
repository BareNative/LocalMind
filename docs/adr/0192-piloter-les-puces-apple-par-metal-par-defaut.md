# 0192. Piloter les puces Apple par Metal par défaut

- **Statut** : proposée
- **Date** : 2027-01-01
- **Tickets et PR liés** : #586 ; suit l'[ADR 0191](0191-calculer-les-matrices-arrondies-par-metal.md) et l'[ADR 0072](0072-metal-par-le-peripherique-a-flux.md)

## Contexte

Sur un Mac, LocalMind passait par Vulkan (MoltenVK) à moins qu'on ne demande Metal. Par les mêmes appels, Metal est plus rapide sur un
Apple M2 pour tous les calculs mesurés, sauf ceux de la vision, où les deux se valent ([mesures](../inference/metal.md)). Depuis l'ADR
0191, il a aussi les matrices arrondies : 0,54 s par jeton contre 1,33 pour Mistral 5 Nano, et un premier jeton en 9,8 s contre 41,6.

## Décision

- Quand personne n'a choisi d'API, **Metal pilote une puce que ses noyaux prennent en charge**. Vulkan pilote tout le reste, dont les
  GPU virtuels. Ce n'est pas un repli : aucune raison n'est affichée.
- `--device-api vulkan`, ou le même réglage dans l'interface, impose Vulkan.
- La valeur par défaut du réglage est `metal` sous macOS. Un choix que la recherche automatique avait mesuré sous Vulkan n'est donc plus
  appliqué sans qu'on l'ait demandé.

## Mesures

MacBook Air M2, 16 Go, Mistral 5 Nano, aucun réglage, température 0, 200 jetons, d'autres programmes ouverts, un essai : 86 s de
génération, soit **2,3 jetons par seconde**, premier jeton en 8,7 s, 4,3 Go du modèle sur le GPU. Le README donnait 0,86 par Vulkan.

## Alternatives écartées

- **Mesurer les deux API au chargement** : ouvrir les deux et y copier des matrices coûte des secondes, pour un résultat qui n'a pas varié.
- **Attendre la recherche automatique** : peu de gens la lancent, et l'écart est trop grand pour les laisser sans.

## Conséquences

- Les réponses peuvent différer un peu de celles de Vulkan : l'ordre des sommes n'est pas le même.
- Les lignes par groupe, les matrices coopératives et les autres choix propres à Vulkan n'agissent plus sur un Mac par défaut.
- Une seule puce a été mesurée. Une puce où Vulkan serait plus rapide se corrige par le réglage.
