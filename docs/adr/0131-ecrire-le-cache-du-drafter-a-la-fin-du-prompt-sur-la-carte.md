# 0131. Écrire le cache du drafter à la fin du prompt, sur la carte

- **Statut** : proposée
- **Date** : 2026-12-28
- **Tickets et PR liés** : #424 ; complète les ADR [0122](0122-charger-le-drafter-a-cote-d-une-carte-qui-lit-tous-les-experts.md) et [0123](0123-garder-sur-la-carte-les-flux-d-un-prompt.md)

## Contexte

Le drafter a dans son cache d'attention une ligne par position du prompt. Pour les écrire, les flux des jetons revenaient à l'hôte (12 288 valeurs chacun), qui les normalisait et renvoyait le tout à la carte par paquets de
128, avec un aller-retour pour chaque produit. Sur 2 048 jetons, cela prenait 0,18 s, dont 0,12 s pour la seule projection d'entrée, et la carte attendait presque tout ce temps.

## Décision

- **Le dernier programme d'un prompt écrit ces lignes**, à partir des flux qui sont déjà sur la carte. L'hôte n'envoie que l'embedding du jeton qui suit chaque position ; reviennent les lignes, que son cache garde aussi, et
  l'état caché du dernier jeton.
- **Les flux ne reviennent plus à l'hôte** quand personne ne les lit : ni sans drafter, ni avec un drafter dont les matrices sont sur la carte.
- **Les normes gardent les bits de l'hôte** (ADR 0123). L'écriture des lignes est celle de l'attention creuse, mise en commun.
- **L'ancien chemin reste** pour un drafter hors de la carte et pour un prompt lu couche par couche. `tests/GpuEngineTests.cpp` compare les propositions des deux chemins, quel que soit le découpage du prompt.

## Mesures

Radeon AI PRO R9700, Ryzen 9 3900X, Mistral 5 Nano, les deux versions en alternance, sur une machine occupée par ailleurs : une course par ligne, la meilleure de deux pour la prose courte.

| Prompt | Avant (jetons/s) | Après (jetons/s) |
|---|---:|---:|
| Français, 2 077 jetons | 679 | 775 |
| Prose, 2 077 jetons | 755 | 828 |
| Code, 2 077 jetons | 750 | 852 |
| Prose, 11 439 jetons | 704 | 747 |

Les réponses sont les mêmes. Sur la prose courte, le drafter propose et place autant de jetons qu'avant.

## Alternatives écartées

- **Écrire ces lignes après le premier jeton** : l'attente change de place, elle ne disparaît pas.
- **De plus grands paquets depuis l'hôte** : moins d'allers-retours, mais les flux et les entrées passent toujours deux fois par le lien.

## Conséquences

- Trois petites constantes de plus sur la carte. La mémoire de travail ne grandit pas : les lignes se calculent dans celle des sous-couches, par morceaux si elle est petite.
