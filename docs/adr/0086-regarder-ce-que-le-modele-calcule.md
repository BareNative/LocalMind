# 0086. Regarder ce que le modèle calcule, sans y toucher

- **Statut** : proposée
- **Date** : 2026-12-24
- **Tickets et PR liés** : #349 ; complète les ADR 0008, 0039 et 0040

## Contexte

Le moteur dit ce qu'il fait : le temps de chaque étape (ADR 0039), les routes et les caches (ADR 0040). Il ne dit rien de ce que le modèle calcule. #349 veut le
montrer en direct. La première étape est une sonde dans le moteur. Où la montrer, et sous quelle forme, reste à décider.

## Décision

- **Une sonde (`lm.insight`) garde, pour chaque token, la norme de chaque flux du résiduel après chaque couche, et les experts choisis avec leurs poids.** Un bit dit si la carte
  ou le processeur a calculé l'expert. Les valeurs sont dans des tableaux plats, que WebFront passe à la page sans JSON.
- **Elle est absente par défaut** : sans sonde, le moteur ne lit et ne copie rien de plus.
- **Elle ne change aucun bit.** Un scénario compare les logits avec et sans elle, sur le processeur et sur chaque carte, que la carte tienne tous les experts, une partie ou aucun.
- **Les normes sont calculées sur l'hôte**, par le même code pour tous les chemins. Un programme de token entier recopie donc les flux après chaque couche.
- **Elle ne garde ni token ni état caché** : on peut retrouver le texte à partir d'un état caché (ADR 0008).
- Elle garde les 4 096 derniers tokens. Un token repris ou relu en est retiré.

Avec Mistral 5 Nano sur une Radeon AI PRO R9700, la génération passe de 41,8 et 41,9 jetons par seconde sans sonde à 40,8 et 40,9 avec, en courses alternées et avec les
mêmes jetons : 2,5 % de moins, seulement quand on regarde.

## Alternatives écartées

- **Étendre l'enregistrement des routes** (`localmind.routes`) : son format est fait pour rejouer les caches, et un fichier de plus par course n'est pas une vue en direct.
- **Une étape de programme qui calcule la norme sur la carte** : moins de copies, mais un noyau de plus sur quatre API pour un chemin qui ne sert que quand on regarde.

## Conséquences

- Le moteur dense n'a pas encore de sonde, et le dit.
- Une vue de l'espace latent demandera les états cachés : ils devront rester en mémoire, et seulement tant qu'une vue les demande.
