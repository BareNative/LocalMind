# 0025. MTP quand la carte ne garde qu'une partie des experts : une proposition, couche par couche

- **Statut** : proposée
- **Date** : 2026-12-20
- **Tickets et PR liés** : #94, #118

## Contexte

L'ADR 0010 ne charge pas le drafter sur GPU parce qu'il y ralentissait la génération. Mesuré à nouveau sur un i7-8700,
16 Go de RAM, RTX 4060 Ti 16 Go (Windows, MSVC), Mistral 5 Nano, 100 tokens à température 0 ; la carte garde environ
2 300 experts sur 14 336.

| Passe de vérification | Propositions | Code (tokens/s) | Texte (tokens/s) | Acceptées |
| --- | --- | --- | --- | --- |
| Sans MTP | — | 1,92 | 2,13 | — |
| Un programme GPU par token | 3 | 1,02 | 1,01 | 62/86, 49/92 |
| Couche par couche | 3 | 1,59 | 1,67 | 63/87, 51/94 |
| Couche par couche | 2 | — | 1,95 | 47/85 |
| Couche par couche | 1 | 2,12 | 2,21 | 43/56, 39/60 |

Deux causes. Un programme qui fait un token s'arrête à chaque couche dont un expert manque sur la carte, c'est-à-dire
presque toutes, et chaque token d'une passe lit ses experts séparément. Et les experts routés, calculés par le CPU,
dominent le temps du token : leur coût est proportionnel au nombre de couples (token, expert), que le token proposé soit
accepté ou refusé.

## Décision

Quand un GPU calcule le tronc sans garder tous les experts routés : la passe de vérification va couche par couche, comme un
prompt (chaque expert y est lu une fois pour tous les tokens qui l'ont choisi), et le drafter ne propose qu'un token. Quand
la carte garde tous les experts, rien ne change (un programme par token, trois propositions) ; sans GPU non plus.

La décision de l'ADR 0010 reste : le planificateur ne charge pas le drafter sur GPU. Deux courses par configuration avec
le code final donnent 2,05 et 2,00 tokens/s sans MTP contre 2,10 et 1,86 avec, sur le code ; 2,28 et 2,30 contre 2,18 et
2,41 sur le texte. C'est la parité, pas un gain.

## Pourquoi le MTP ne va pas plus vite ici

- Juger une proposition coûte les experts d'un token entier. Avec 65 à 77 % d'acceptation, le tronc évalue environ 1,1 token
  par token écrit : le travail dominant ne diminue pas, seuls les octets lus sont partagés.
- Ce que le MTP économise, les passes du tronc sur la carte (mélangeurs, experts partagés, tête), est de l'ordre de ce que
  coûte le brouillon lui-même (4 à 5 s sur environ 50).
- Sans aucun expert sur la carte (`deviceExperts = 0`, le scénario du vrai modèle), il perd encore : 0,80 et 0,81 token/s
  contre 0,93.

## Alternatives écartées

- **Garder trois propositions** : 17 à 25 % plus lent que sans MTP, même couche par couche.
- **Un programme par token avec cache partiel** : deux fois plus lent.
- **Charger le drafter sur GPU** : parité seulement, pour 1,7 Gio de mémoire pris aux experts.

## Conséquences

- `--mtp on` ne coûte plus la moitié de la vitesse sur une carte de 16 Go.
- Les tokens sont ceux de la lecture token par token à arithmétique égale (vérifié avec le vrai modèle sans expert sur la
  carte). Avec un cache partiel ils peuvent différer aux derniers bits selon qui calcule un expert (#118), comme avant.
- Non mesurés : une carte qui garde tous les experts (Nano en demande 44,6 Gio), ou la plupart d'entre eux ; la R9700 de
  l'ADR 0010, où le seuil « tous les experts » pourrait être trop prudent ; la génération échantillonnée.
- Un calcul des experts plus rapide sur CPU, ou un drafter moins cher, appelle une nouvelle mesure.

## Remesure avec les noyaux AVX2

Les mesures ci-dessus datent d'avant la compilation des noyaux AVX2 avec MSVC. Avec des experts environ sept fois plus
rapides sur le processeur, mêmes textes (tokens/s) :

| Passe de vérification | Propositions | Code | Texte |
| --- | --- | --- | --- |
| Sans MTP, deux courses | — | 3,52 et 3,46 | 3,79 et 3,85 |
| Couche par couche (retenu), deux courses | 1 | 3,45 et 3,73 | 3,74 et 3,58 |
| Un programme GPU par token | 1 | 2,66 | 2,80 |
| Couche par couche | 3 | 2,80 | 2,32 |
| Un programme GPU par token | 3 | 1,55 | 1,65 |

Sans aucun expert sur la carte, avec le vrai modèle : 1,02 et 1,14 token/s avec le drafter contre 1,14 et 1,17 sans, et les
mêmes tokens. La décision ne change pas.
