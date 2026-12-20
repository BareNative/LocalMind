# 0036. MTP sur GPU : ce que coûte une passe, et le seuil à franchir

- **Statut** : proposée
- **Date** : 2026-12-21
- **Tickets et PR liés** : #94 ; complète les ADR 0010 et 0025

## Contexte

L'ADR 0010 a mesuré une perte de 35 à 43 % avec la prédiction multi-tokens sur GPU, passe de quatre tokens à l'appui. Depuis,
l'ADR 0025 a limité la spéculation à une proposition quand la carte ne tient pas tous les experts, et les programmes de token
entier (ADR 0018) ont accéléré le token seul. Le ticket #94 demande où va le temps d'une passe, et si elle peut devenir plus
rapide que les tokens lus un à un.

Mesures du 2026-12-21, Mistral 5 Nano, Radeon AI PRO R9700 (RADV), Ryzen 9 3900X, génération gloutonne, cache d'experts de
la carte à son budget par défaut (environ 6 900 des 14 336 experts), `localmind --run --gpu 0`, trois essais croisés par
prompt, 160 tokens :

| Prompt | sans MTP (tokens/s) | avec MTP (tokens/s) | propositions acceptées |
| --- | --- | --- | --- |
| ciel bleu | 11,0 / 12,7 / 12,7 (moyenne 12,1) | 11,2 / 11,5 / 11,4 (moyenne 11,3) | 67 sur 92 (73 %) |
| fonction C++ | 7,6 / 9,7 / 10,3 (moyenne 9,2) | 9,6 / 10,4 / 10,7 (moyenne 10,2) | 68 sur 91 (75 %) |

Sans MTP la dispersion d'un essai à l'autre (7,6 à 10,3 pour le même prompt) vient probablement de ce que le cache d'experts contient au
début (il se remplit depuis le profil d'usage) ; avec MTP elle est moindre. L'écart moyen est de −7 % à +11 % : la perte de l'ADR 0010 n'existe plus, et il n'y a
pas de gain non plus.

Une passe de deux tokens (le jeton connu et une proposition) contre un token seul, scénario « Several tokens in one pass of
the real model, and back », 560 lectures d'experts toutes servies par le cache de la carte (ms) :

| | attention linéaire | attention éparse | experts routés | experts partagés | tête | total |
| --- | --- | --- | --- | --- | --- | --- |
| passe de 2 | 55 | 5 | 45 | 32 | 8 | 145 |
| 1 token seul | 22 | 3 | 16 | 14 | 4 | 61 |

Une passe de quatre coûte 293 ms contre 4 × 61 = 244 ms. Le temps par partie croît donc avec le nombre de tokens : la passe par
couches (`forwardChunk`) ne partage rien sur la carte, et chaque token y coûte 72 ms, plus que les 61 ms du programme de token entier.
Avec des horodatages de la carte par opération (à titre indicatif : les produits indépendants d'une couche se chevauchent, et le
temps d'un produit absorbe celui de ses voisins), les produits matrice-vecteur du tronc prennent 120 ms dans la passe de quatre
contre 35 ms pour un token seul : leur coût suit le nombre de vecteurs.

## Décision

Nous gardons la décision de l'ADR 0010 : le drafter n'est chargé que là où un gain a été mesuré, et la carte n'en est pas.
Ce qui change est la raison : la perte est de l'ordre de la dispersion, et le drafter coûte 1,7 Gio de mémoire de la carte
(des experts de moins dans son cache) pour rien.

Nous fixons le seuil à franchir. Un cycle de spéculation à une proposition produit 1 + a tokens, avec a la part des propositions
acceptées (0,73 à 0,75 ici), et coûte le brouillon (de l'ordre de 0,2 token) plus une passe de deux tokens. Il rapporte donc
si la passe de deux coûte moins de (1 + a − 0,2) ≈ 1,5 fois un token seul. Elle en coûte aujourd'hui 2,4 fois. Une passe de
trois tokens, à a₂ ≈ 0,5 pour la seconde proposition, demanderait moins de 2,2 fois.

Le scénario de passe affiche désormais le détail par partie de la passe et des tokens seuls, la largeur de la passe
(`LOCALMIND_TEST_PASS`) et les accès au cache, pour mesurer ce seuil après chaque changement.

## Alternatives écartées

- **Charger le drafter sur GPU** : ni gain ni perte mesurables, et 1,7 Gio de moins pour les experts.
- **Faire lire la passe par des programmes de token entier**, comme quand la carte tient tous les experts : essayé, la passe
  vaut au mieux deux tokens seuls (122 ms au lieu de 145), mais le débit de bout en bout baisse de 11,5 à 10,4 tokens/s : les experts que la
  carte n'a pas sont alors calculés un token à la fois par le CPU, au lieu d'être lus une fois pour les deux (ADR 0025).
- **Répartir les lignes d'un produit sur plus de groupes de travail** (1, 4 ou 8 lignes par groupe au lieu de 64,
  mêmes sommes, mêmes bits) pour mieux occuper la carte : le débit passe de 16,3 tokens/s (sur un cache fixé, hors MTP) à 9,1–9,4, 8,3–8,8 et 6,9–7,7. Les produits d'une
  couche qui ne dépendent pas les uns des autres se chevauchent déjà sur la carte avec 64 lignes par groupe ; avec moins, chaque produit
  occupe plus de groupes et ils se gênent. Le temps d'un produit pris isolément n'est pas celui qu'il coûte dans le programme.
- **Un shader qui lit les poids une fois pour plusieurs vecteurs** : déjà essayé dans l'ADR 0010, sans gain.

## Conséquences

- La suite, si on veut un gain : une passe dont le coût croît moins vite que le nombre de ses tokens, c'est-à-dire des produits
  du tronc qui servent plusieurs tokens à la fois dans le même programme que les récurrences, sans retour à l'hôte entre
  les couches. Le seuil ci-dessus dit combien il faut gagner : de 2,4 à 1,5 token seul pour la passe de deux.
- Une mesure qui passe sous ce seuil, sur la R9700 ou sur une autre carte, appelle une ADR qui remplace celle-ci et l'ADR 0010.
- Restent non mesurés : les autres cartes, la mémoire unifiée, l'échantillonnage et le long contexte.
