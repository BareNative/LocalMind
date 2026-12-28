# 0116. Calculer côte à côte les experts des jetons d'une passe

- **Statut** : proposée
- **Date** : 2026-12-28
- **Tickets et PR liés** : #408 ; complète les ADR [0111](0111-ne-proposer-que-ce-qui-sera-sans-doute-accepte.md), [0112](0112-enregistrer-le-jeton-suivant-et-calculer-les-experts-a-cote-du-mixeur.md) et [0113](0113-garder-sur-la-carte-les-experts-qu-elle-vient-de-lire.md)

## Contexte

Avec le drafter, une passe calcule un à quatre jetons. Des repères de temps, triés par taille de passe, montrent que chaque jeton de plus coûtait 9 à 16 ms, presque autant qu'un
jeton seul, alors que les grandes matrices ne sont lues qu'une fois pour tous. Trois causes :

- les étapes d'experts des jetons partageaient le compteur des places de l'ADR 0113. L'ordonnanceur de l'ADR 0112 y voyait une dépendance et les mettait en file, quatre vagues par jeton et par couche ;
- la liste des experts de chaque arène était faite par une seule invocation, qui relisait les dix emplacements pour chaque arène : 77 µs par couche, soit 2,2 ms par jeton, même seul ;
- les routeurs des jetons se suivaient, parce que chacun peut lever le drapeau d'arrêt.

## Décision

- **Chaque jeton d'une passe a son compteur et sa part des places**, `keptExperts() / n`. Leurs experts ne partagent plus rien et vont dans les mêmes vagues.
- **Un groupe entier fait la liste** : les emplacements sont lus une fois, ensemble, puis chaque invocation s'occupe de ses arènes.
- **Un seul pas route tous les jetons** (`Program::route(..., tokens)`), un groupe par jeton. Le drapeau garde le plus petit numéro : le premier jeton à qui il manque un expert. Ceux qui
  le suivent ont pu choisir ou non, et le moteur ne lit pas leur choix. Les autres backends routent un jeton après l'autre, comme avant.

## Mesures

Radeon AI PRO R9700 (RADV), Mistral 5 Nano, réglages par défaut. Durée du programme de la carte, prose, selon le nombre de jetons, avant puis après les deux premiers points :

| Jetons de la passe | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|
| Avant (ms) | 22,4 | 31,3 | 41,5 | 57,2 |
| Après (ms) | 19,9 | 25,8 | 33,8 | 46,2 |

Génération de 256 jetons, en jetons par seconde ; mêmes textes partout. « Avant » : une course ; « après », avec le routeur commun : deux courses.

| Texte | Sans drafter, avant | après | Avec, avant | après |
|---|---:|---:|---:|---:|
| Français | 39,2 | 43,5 et 43,6 | 35,3 | 44,6 et 44,7 |
| Prose | 39,3 | 43,6 et 43,6 | 41,5 | 47,7 et 48,1 |
| Code | 39,0 | 43,1 et 43,2 | 40,0 | 46,5 et 46,8 |

## Alternatives écartées

- **Retarder les grandes matrices pour qu'elles tournent pendant la lecture par le lien** : aucun gain, avec ou sans la liste rapide.
- **Des seuils plus bas pour le drafter**, puisqu'un jeton de plus coûte moins : 47,2, 44,0 et 43,1 jetons par seconde avec 0,45 et 0,8, et moins encore plus bas. Ceux de l'ADR 0111 restent.
- **Lire une seule fois un expert que plusieurs jetons demandent** : parmi ceux que la carte lit par le lien, 5 à 13 % seulement sont des doublons.

## Conséquences

Le drafter gagne maintenant sur les trois textes, de 2 à 10 %. Il reste désactivé par défaut à côté d'une carte : le changer est une autre décision, et rien n'est mesuré sur d'autres cartes.
