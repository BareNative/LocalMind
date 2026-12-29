# 0144. Tirer plus de candidats au remplacement d'un expert

- **Statut** : proposée
- **Date** : 2026-12-29
- **Tickets et PR liés** : #408

## Contexte

La carte ne tient qu'une moitié des experts. Quand un expert qui lui manque y entre, il prend la place du moins utile de huit experts tirés au hasard. Lire à travers le lien ceux qui manquent prend environ un septième du temps d'une passe.

Rejouées dans un simulateur, trois générations enregistrées montrent que ces huit tirages laissent souvent partir un expert encore utile.

## Décision

- **Le remplacement tire 64 candidats** au lieu de 8 dans le cache de la carte. La valeur d'un expert ne change pas.
- La réserve de l'hôte garde ses 8 tirages : elle n'a pas été mesurée.

## Mesures

Radeon AI PRO R9700, Ryzen 9 3900X, Mistral 5 Nano, tronc entier sur la carte (`--whole-trunk on`), 7 250 places, 300 jetons, une course chacune, sur une machine occupée par ailleurs. Les experts manquants sont ceux de la génération seule.

| Prompt | Manquants par jeton, 8 tirages | 64 tirages | Génération, 8 tirages (jetons/s) | 64 tirages |
|---|---:|---:|---:|---:|
| Prose | 12,4 | 11,1 | 74,7 | 77,8 |
| Code | 10,0 | 10,0 | 82,4 | 83,7 |
| Français | 15,3 | 13,5 | 77,6 | 77,2 |

Le nombre d'experts manquants est la mesure sûre ; la vitesse varie de 1 à 2 % d'une course à l'autre. Les réponses sont les mêmes.

## Alternatives écartées

- **512 tirages, avec un oubli plus rapide** (usages divisés par deux tous les 32 jetons) : 12,0, 10,0 et 13,4 manquants, rien de mieux au total.
- **Oublier tous les 64 jetons au lieu de 256** : 11,2, 10,1 et 13,3 manquants, la même chose.
- **Chercher le moins utile de tous** : le tirage évite de parcourir toutes les places à chaque remplacement, et le gain est déjà là avec 64.

## Conséquences

- Le choix ne dépend pas de la carte, mais du modèle et du texte : la constante est la même partout.
- Rejouer une route enregistrée avec une version antérieure ne donne plus les mêmes remplacements. L'enregistrement de référence des tests a été refait.
