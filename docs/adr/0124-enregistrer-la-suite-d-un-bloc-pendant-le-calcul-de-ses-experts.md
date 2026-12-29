# 0124. Enregistrer la suite d'un bloc pendant le calcul de ses experts

- **Statut** : proposée
- **Date** : 2026-12-28
- **Tickets et PR liés** : #424 ; complète l'[ADR 0123](0123-garder-sur-la-carte-les-flux-d-un-prompt.md), sur le mécanisme de l'[ADR 0093](0093-mesurer-le-rejeu-et-la-preparation-des-programmes-vulkan.md)

## Contexte

Avec les flux sur la carte, un prompt de 2 077 jetons se lit en 4,9 s environ. L'hôte y attendait la carte 232 fois par bloc de 2 048 jetons, une fois par morceau de 256, et la carte attendait l'hôte
pendant qu'il enregistrait ses commandes : une demi-seconde. Après le tronc, un seul cœur préparait les lignes du cache du drafter, en 0,3 s.

## Décision

- **Deux programmes par bloc du modèle.** Le premier calcule les experts choisis. Le second fait tout ce qui ne dépend pas de ce choix : leur mélange, la fin du bloc, le début du suivant,
  jusqu'aux scores de son routeur.
- **Le second est enregistré pendant que la carte exécute le premier** (`Device::prepare`). L'hôte n'enregistre plus, carte arrêtée, que les produits des experts.
- **Les lignes du drafter sont préparées sur tous les cœurs.**

## Mesures

Radeon AI PRO R9700, Ryzen 9 3900X, Mistral 5 Nano, une course par ligne, les deux versions en alternance.

| Prompt | Avant (jetons/s) | Après (jetons/s) |
|---|---:|---:|
| Prose, 2 077 jetons | 412 | 504 |
| Français, 2 077 jetons | 428 | 503 |
| Code, 2 077 jetons | 429 | 505 |
| Prose, 11 439 jetons | 402 | 498 |

Les réponses sont les mêmes. La génération ne change pas : de 48 à 56 jetons/s selon le texte, avant comme après.

## Alternatives écartées

- **Un seul programme par bloc**, experts compris : essayé, il ne gagnait presque rien. L'hôte ne peut l'enregistrer qu'après son choix, carte arrêtée.
- **Envoyer plusieurs programmes sans attendre** : un périphérique n'en a qu'un en cours, et le changer toucherait tous les backends.

## Conséquences

- Un second programme réunit tous les morceaux d'un bloc : ses commandes et ses transferts sont plus gros, et la mémoire de transfert avec.
- Les secondes par genre de sous-couche viennent toutes de la carte sur ce chemin ; le temps de l'hôte n'est compté dans aucune.
- Restent les experts, environ 1,8 s sur 4,1, dont 0,6 à 0,8 s à lire ceux que la carte n'a pas.
