# 0125. Copier d'avance les experts probables du bloc suivant, sur d'autres files de la carte

- **Statut** : proposée
- **Date** : 2026-12-28
- **Tickets et PR liés** : #424 ; complète l'[ADR 0124](0124-enregistrer-la-suite-d-un-bloc-pendant-le-calcul-de-ses-experts.md) et l'[ADR 0102](0102-lire-les-prompts-par-grands-morceaux.md) ; revient, pour la lecture d'un prompt, sur ce qu'observait l'[ADR 0055](0055-attendre-la-copie-des-experts-vers-le-cache.md)

## Contexte

À la lecture d'un prompt, la carte copie depuis la mémoire de l'hôte les experts que son cache n'a pas : 0,6 à 0,8 s sur 4,1 pour 2 077 jetons. Placer ces copies à côté des produits des autres experts,
dans la même file de commandes, n'a rien gagné (497 à 506 jetons/s, contre 500 à 509).

Un programme d'essai a mesuré, sur une Radeon AI PRO R9700 (RADV), une copie de 512 Mio et un calcul de 124 ms :

| | Copie | Calcul |
|---|---:|---:|
| L'une après l'autre, même file | 145 ms en tout | |
| Une file de calcul séparée, pendant le calcul | 70 ms (7,7 Go/s) | 124 ms |
| Deux files séparées, pendant le calcul | 40 ms (13,3 Go/s) | 124 ms |
| Quatre files séparées, pendant le calcul | 42 ms (12,9 Go/s) | 124 ms |

Dans d'autres files, les copies ne ralentissent pas le calcul ; dans la même, elles s'y ajoutent.

## Décision

- **Une carte dédiée qui a une famille de files de calcul séparée en ouvre deux de plus**, pour les seules copies de `Device::bringExperts`. Les programmes gardent la leur.
- **Pendant que la carte calcule la fin d'un bloc et le routeur du suivant, elle copie les experts que ce suivant demandera probablement** : ceux que le cache n'a pas, dans l'ordre d'usage dont se sert déjà le cache.
  L'hôte attend la fin des copies avant d'envoyer les produits. Un sémaphore à compteur (« timeline ») par file rend ce qu'elles ont écrit visible aux programmes, ce qu'une fence ne garantit pas. Un expert prévu à tort est ignoré ; un expert non prévu passe par la zone de transit, comme avant.
- **Leur place est prise au cache** : 7/16 des experts d'un bloc, soit 224 emplacements sur environ 6 340, et jamais plus d'un huitième. Elle compte dans la limite d'experts demandée par l'utilisateur. Rien n'est réservé quand le cache peut tenir tous les experts, ni quand la carte ne peut pas les lire tous dans l'arène.

La prévision ne change que l'endroit où un expert est lu, jamais ce qui est calculé.

## Mesures

Radeon AI PRO R9700, Ryzen 9 3900X, Mistral 5 Nano, les deux versions en alternance : une course par ligne pour les prompts courts, deux pour le long.

| Prompt | Lecture avant (jetons/s) | Lecture après | Génération avant | Génération après |
|---|---:|---:|---:|---:|
| Prose, 2 077 jetons | 505 | 582 | 57 | 56 |
| Français, 2 077 jetons | 500 | 545 | 53 | 49 |
| Code, 2 077 jetons | 482 | 543 | 52 | 52 |
| Prose, 11 439 jetons | 492 et 494 | 543 et 547 | 49 et 49 | 47 et 47 |

Les réponses sont les mêmes. D'autres programmes occupaient le processeur pendant ces mesures ; sous forte charge (moyenne de 13 à 28), le gain de lecture du prompt long a disparu ou s'est inversé dans deux paires sur trois.

## Alternatives écartées

- **Les copies dans la file des programmes** : essayé, sans gain.
- **La file de transfert** : ce pilote n'en montre aucune sur cette carte.
- **Réserver plus ou moins de place** : sur la prose, 4/16, 10/16 et 14/16 donnent de 555 à 564 jetons/s ; sur le français et le code, 4/16 donne 554 et 552, contre 580 et 569 pour 7/16.

## Conséquences

- Les tampons des experts sont partagés entre deux familles de files (`VK_SHARING_MODE_CONCURRENT`).
- Tout ce qui écrit dans l'arène ou dans le cache attend d'abord les copies en cours : une lecture annulée peut en laisser.
- Le cache perd environ 3,5 % de ses emplacements, y compris pour la génération, qui ralentit de 3 à 4 % après le prompt long. Les rendre au cache une fois le prompt lu reste à faire.
- HIP, CUDA, Metal et Direct3D 12 ne changent pas : `bringsExperts()` y est faux.
- `expertsAhead`, dans les statistiques, compte les experts copiés d'avance et réellement demandés.
