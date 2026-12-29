# 0151. Couvrir les experts avec l'arène et la carte

- **Statut** : proposée
- **Date** : 2026-12-29
- **Tickets et PR liés** : #493, #510

## Contexte

Le drafter (ADR 0122) et la garde des experts lus par la carte (ADR 0113) demandaient une arène de **tous** les experts. La borne de l'ADR 0150 la réduit à environ 40 Gio sur 44,6 pour Mistral 5 Nano : les deux étaient perdus, pour 10 % d'experts absents de l'arène. Or l'arène cède d'abord les experts que la carte a déjà, et la carte en garde bien plus que ces 10 %.

## Décision

- **Il suffit que l'arène et le cache de la carte contiennent tous les experts à eux deux.** L'arène ne doit pas manquer de plus d'experts que le quart des places du cache.
- Un expert qui quitte la carte est récrit dans l'arène si elle ne l'a pas. Ce chemin existait déjà.
- La même règle vaut pour le drafter, les experts gardés et ceux que la carte prend d'avance pendant un prompt.
- Le quart est un choix prudent, pas une valeur mesurée. `--mtp off` et `--expert-ram` permettent toujours d'imposer autre chose.

## Mesures

Radeon AI PRO R9700, Mistral 5 Nano, API compatible OpenAI, 256 jetons, moteurs de copie, limite du pilote de 46,1 Gio. Génération en jetons/s ; une course avec la borne seule, deux ensuite, dans une autre série :

| Prompt | Réglages | Borne seule (ADR 0150) | Avec cette décision | Strata 0.2.38 |
|---|---|---:|---:|---:|
| Prose, 2 077 jetons | par défaut | 44,3 | 58,6 ; 59,6 | 81,9 ; 85,7 |
| Prose, 2 077 jetons | tronc entier sur la carte | 55,7 | 76,0 ; 78,5 | |
| Code, 2 077 jetons | par défaut | 42,3 | 66,1 ; 67,9 | 79,0 ; 80,3 |
| Code, 2 077 jetons | tronc entier sur la carte | 57,5 | 80,4 ; 82,4 | |
| Prose, 11 439 jetons | par défaut | 46,0 | 66,5 ; 67,8 | 83,8 ; 87,4 |
| Prose, 11 439 jetons | tronc entier sur la carte | 63,2 | 80,3 ; 82,4 | |

La mémoire partagée est montée à 41,5 Gio au plus, sans refus du noyau.

## Alternatives écartées

- **Une arène des seuls experts que la carte n'a pas** : elle serait deux fois plus petite, mais presque chaque éviction demanderait une écriture par le lien. L'ADR 0113 a mesuré 2,4 ms d'échanges par jeton au lieu de 0,24.

## Conséquences

- Il faut un peu moins de mémoire pour le même fonctionnement, sur toute machine.
- Un expert absent des deux mémoires est lu sur le disque, comme avec une petite arène. Cela arrive pendant le remplissage, ou après un prompt qui a emprunté des places du cache.
