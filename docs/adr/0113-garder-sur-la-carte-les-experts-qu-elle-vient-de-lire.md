# 0113. Garder sur la carte les experts qu'elle vient de lire

- **Statut** : proposée
- **Date** : 2026-12-28
- **Tickets et PR liés** : #408 ; complète les ADR 0101 et 0111

## Contexte

La carte calcule les experts absents de son cache en les lisant dans l'arène (ADR 0101) : 32 par jeton, sur 280, avec Mistral 5 Nano et `--vram 26`. En admettre un coûtait trois passages :
une seconde lecture par le lien, une copie, et l'écriture de l'expert évincé dans l'arène. La politique du cache n'en admettait donc qu'un par jeton environ, et
suivait mal le texte. L'ADR 0111 a mesuré qu'une politique plus vive, à ce prix, ralentit.

Une simulation sur les routes d'un texte de 256 jetons dit ce que vaudrait une admission gratuite : 19 absents par jeton au lieu de 32.

## Décision

- **Le noyau des experts écrit dans la mémoire de la carte ce qu'il lit chez l'hôte**, dans les 32 places de passage qui servent déjà aux prompts. L'admission n'est plus qu'une copie interne à la carte.
- **L'arène garde ses experts quand la carte en prend une copie.** L'expert évincé n'est récrit que si l'arène ne l'a pas. Cela vaut aussi pour les admissions après un prompt.
- **Un usage par un jeton généré pèse 256 fois un usage dans un prompt ou un profil, et ce poids diminue de moitié tous les 256 jetons.** Le cache suit ainsi le texte en cours.
- **Le tout ne sert que si l'arène peut tenir tous les experts** (48 Go avec Nano). Avec moins, chaque éviction demanderait une écriture par le lien, et la politique reste celle de l'ADR 0101.
- Les enregistrements de routes notent les usages récents et leur vieillissement ; un enregistrement plus ancien se rejoue comme avant.

## Mesures

Radeon AI PRO R9700, Ryzen 9 3900X, Mistral 5 Nano, 256 jetons générés, `--vram 26 --expert-ram 50`, le même profil d'experts au départ de chaque course.
Deux courses par bras, en alternance ; les textes sont identiques.

| Texte | Avant (jetons/s) | Après (jetons/s) |
|---|---|---|
| Français | 31,9 et 32,1 | 35,1 et 35,3 |
| Prose | 32,1 et 32,3 | 35,3 et 35,2 |
| Code | 31,6 et 31,8 | 35,0 et 34,4 |

La lecture des prompts ne change pas (244 à 255 jetons/s). Avec `--expert-ram 26`, où l'ancienne politique reste en place, rien ne change :
32,4 et 32,5 jetons/s avant, 32,6 et 32,7 après.

## Alternatives écartées

- **La même politique avec une arène plus petite**, en récrivant les experts évincés : 2,4 ms d'échanges par jeton au lieu de 0,24, et aucun gain (32,9 à 33,2 jetons/s contre 32,7 à 33,1, une course par essai du prototype).
- **Faire des places de passage des emplacements du cache**, sans copie : la copie ne coûte que 0,24 ms par jeton, et le noyau devrait écrire dans plusieurs tampons.

## Conséquences

- Il faut une arène de tous les experts, dans une mémoire qui ne peut pas être paginée : 48 Go avec Nano.
- Le cache ne dépend plus seulement de ce qui a été le plus demandé : après un changement de sujet, il se renouvelle en quelques dizaines de jetons.
- Au-delà de 32 experts absents dans un jeton, ou dans une passe du drafter, les suivants sont calculés sans être gardés.
- HIP, CUDA, Metal et Direct3D 12 ne gardent pas ce qu'ils lisent : rien ne change pour eux, sauf l'arène qui conserve ses experts.
