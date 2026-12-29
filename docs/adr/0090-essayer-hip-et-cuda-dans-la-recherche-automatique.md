# 0090. Essayer HIP, CUDA et Metal dans la recherche automatique des réglages

- **Statut** : proposée
- **Date** : 2026-12-24
- **Tickets et PR liés** : #208, #194 ; complète les ADR 0028, 0070 et 0079

## Contexte

Une carte peut être pilotée par Vulkan ou par son API native. Laquelle est la plus rapide dépend du modèle : sur la même Radeon AI PRO R9700, le protocole a adopté HIP pour Ministral 8B et l'a rejeté pour
Mistral 5 Nano (ADR 0070). L'utilisateur devait le savoir et le demander.

La recherche automatique (`--benchmark --optimise`) compare déjà les réglages un à un sur la machine, mais pas celui-là.

## Décision

- **La recherche essaie les API dont le runtime montre la carte en usage**, qu'elle soit fixée ou choisie par la recherche. Sans recherche, Vulkan reste le défaut : les ADR 0070 et 0079 ne changent pas.
- **Un repli n'est pas une mesure.** Si Vulkan a calculé à la place de l'API demandée, la valeur n'est ni retenue ni montrée parmi les effets mesurés.
- **L'API devient une condition des autres valeurs mesurées.** Un chargement qui en demande une autre à la main n'applique rien de la recherche.
- **Un enregistrement garde la version du runtime HIP ou CUDA qui a servi.** Une autre version le périme, comme un autre pilote.
- **Un runtime n'est ouvert que si un enregistrement le nomme**, car l'ouvrir prend jusqu'à une seconde.

## Alternatives écartées

- **Choisir l'API d'après une table de cartes et de modèles** : une seule carte AMD et une seule carte NVIDIA ont été mesurées.
- **Appliquer le verdict des courses appariées** (`--against`) : elles répondent à une question posée par l'utilisateur, avec dix paires et des garde-fous. La recherche a ses propres seuils, les mêmes pour tous
  les réglages.
- **Périmer les anciens enregistrements quand un runtime est installé** : ils restent vrais pour ce qu'ils ont comparé.

## Conséquences

- Une recherche dure plus longtemps sur une machine qui a HIP ou CUDA : une configuration de plus à mesurer par API.
- La recherche ne regarde pas le 95e centile des écarts entre jetons, que le protocole surveille. Un utilisateur qui y tient compare avec `--against deviceApi=hip`.
- Metal n'a pas de version propre dans l'enregistrement : le pilote de la carte la suit avec le système.
