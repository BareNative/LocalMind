# 0126. Calculer les experts du cache pendant que les derniers arrivent

- **Statut** : proposée
- **Date** : 2026-12-28
- **Tickets et PR liés** : #424 ; complète l'[ADR 0125](0125-copier-d-avance-les-experts-probables-du-bloc-suivant.md)

## Contexte

À la lecture d'un prompt de 2 077 jetons (3,6 s), l'hôte attendait la fin des copies d'avance (ADR 0125) avant d'envoyer le moindre produit : 0,18 s en tout, carte arrêtée. Or la plupart des experts demandés
sont déjà dans le cache.

## Décision

- **Les experts que la carte peut déjà lire partent les premiers**, sans attendre les copies. Ceux qui ont été copiés d'avance suivent dans un second programme, envoyé quand leurs copies sont finies.
- **La suite du bloc est enregistrée pendant le premier programme** (ADR 0124).
- **Un programme n'attend que les copies dont l'hôte a constaté la fin** par `awaitExperts()`. Avant cet appel, aucun programme ne doit se servir des emplacements qu'elles remplissent.

L'ordre des experts ne change rien à ce que chacun donne, et leur mélange vient après tous : les réponses sont les mêmes.

## Mesures

Radeon AI PRO R9700, Ryzen 9 3900X, Mistral 5 Nano, les deux versions en alternance.

| Prompt | Avant (jetons/s) | Après (jetons/s) |
|---|---:|---:|
| Prose, 2 077 jetons | 556 | 583 |
| Français, 2 077 jetons (deux courses) | 572 et 569 | 584 et 583 |
| Code, 2 077 jetons | 565 | 595 |
| Prose, 11 439 jetons (deux courses) | 536 et 539 | 546 et 545 |

## Alternatives écartées

Essayées le même jour sur le texte français, sans gain mesurable :

- **lire à la fois les entrées de deux ou quatre jetons** dans le shader des experts ;
- **exécuter les shaders par 32 invocations** au lieu de 64 ;
- **grouper le produit d'entrée du drafter** sur la carte, au lieu d'un envoi jeton par jeton.

## Conséquences

- Un bloc du modèle peut demander trois programmes au lieu de deux.
- Il reste, hors de la carte, environ 0,2 s après le tronc, surtout pour les lignes du drafter, et 0,1 s pour le choix des experts.
