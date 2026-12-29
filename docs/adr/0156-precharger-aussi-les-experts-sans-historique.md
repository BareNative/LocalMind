# 0156. Précharger aussi les experts dont l'historique ne dit rien

- **Statut** : proposée
- **Date** : 2026-12-29
- **Tickets et PR liés** : #403 ; complète l'ADR [0014](0014-profil-d-usage-des-experts.md)

## Contexte

Au chargement, les caches sont remplis avec les experts du profil d'usage (ADR 0014). À la première utilisation d'un modèle, il n'y a pas de profil : rien n'était chargé, et chaque expert était lu sur le disque quand une passe le demandait, en l'arrêtant. Le problème ne se voyait pas dans nos mesures, faites avec un profil.

## Décision

- **Quand la carte lit dans l'arène les experts qui lui manquent, et que l'arène et le cache ont ensemble une place pour chacun, `warm()` apporte aussi ceux que le profil ne nomme pas**, après les autres, en prenant quelques experts de chaque couche à la fois.
- Le profil d'un autre modèle est toujours ignoré : tout se passe alors comme sans profil.
- **Ailleurs, rien ne change.** Avec des fichiers projetés ou une petite arène, charger des experts au hasard chasserait ceux qu'une requête vient d'apporter.

## Mesures

Radeon AI PRO R9700, Mistral 5 Nano, `--run`, 256 jetons, dossier de données vide, une course par case :

| Prompt | Lecture avant (jetons/s) | Après | Génération avant | Après |
|---|---:|---:|---:|---:|
| Prose, 2 077 jetons | 225 | 954 | 48,3 | 67,4 |
| Code, 2 077 jetons | 218 | 953 | 50,8 | 68,6 |

Avec un profil : 1 042 et 80,4 sur la prose, comme avant. Les textes sont les mêmes. Le chargement complet passe de 14 à 22 s, la durée qu'il a déjà avec un profil. Dans l'interface et l'API, ce remplissage se fait en tâche de fond et les requêtes passent devant.

## Alternatives écartées

- **Livrer un profil avec LocalMind** : la génération d'une première session y gagnerait encore, mais il faudrait choisir des textes représentatifs et un profil par modèle. À étudier à part.

## Conséquences

- La première session reste plus lente que les suivantes : le cache de la carte part d'experts pris sans rien savoir.
