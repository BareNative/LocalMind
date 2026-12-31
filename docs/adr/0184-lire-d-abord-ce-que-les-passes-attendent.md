# 0184. Lire d'abord ce que les passes attendent

- **Statut** : proposée
- **Date** : 2026-12-31
- **Tickets et PR liés** : #403 ; change la taille des lots de l'[ADR 0169](0169-remplir-les-caches-pendant-les-premieres-requetes.md)

## Contexte

Juste après un chargement, la première réponse avance pendant que les caches se remplissent. Les lectures du disque passaient dans une seule file : l'expert qui arrête une passe attendait derrière jusqu'à 128 experts que personne n'attendait encore. Des lots plus grands auraient rempli plus vite, mais allongé cette attente. La réponse restait à environ 15 jetons/s tant que l'arène n'était pas pleine.

## Décision

- **Une demande faite d'avance le dit** (`reads::Request::ahead`). Les lecteurs font d'abord toutes les autres.
- **Quand une passe veut un expert déjà demandé d'avance, sa lecture rejoint les autres** (`Backend::hasten`), si elle n'a pas commencé.
- **Le remplissage à côté d'une réponse demande 256 experts à la fois au lieu de 64**, toujours deux lots en route, puisqu'il ne retient plus les passes.

## Mesures

Ryzen 9 3900X, deux NVMe en RAID 0, Radeon AI PRO R9700, Mistral 5 Nano, réglages par défaut. Question posée dès que le serveur est prêt, secondes depuis la question, deux courses chacune, mêmes textes :

| Prompt | | 1er texte | 16e | 64e | 256e |
|---|---|---:|---:|---:|---:|
| 26 jetons | avant | 4,4 ; 4,5 | 5,4 ; 5,6 | 8,0 ; 8,0 | 10,3 ; 10,4 |
| | après | 4,5 ; 4,3 | 5,3 ; 5,1 | 6,7 ; 6,4 | 8,6 ; 8,5 |
| 2 077 jetons | avant | 7,1 ; 6,8 | 7,3 ; 7,0 | 8,2 ; 7,9 | 10,7 ; 10,3 |
| | après | 6,6 ; 6,7 | 6,9 ; 6,9 | 7,9 ; 7,9 | 10,0 ; 10,0 |

## Alternatives écartées

- **Ne plus attendre la carte avant le prompt**, une course par réglage : premier texte à 3 s, mais le 64e à 10 ou 11 s. Attendre 2 s au lieu de 6 au plus : premier texte 0,5 s plus tôt sur la question courte, plus tard sur 2 077 jetons.
- **Réserver des lecteurs aux passes** (1, 2 ou 4 des huit pour le remplissage tant qu'une passe demande) : rien de plus que les deux files.

## Conséquences

- Une lecture commencée n'est pas interrompue : une passe attend encore qu'un lecteur se libère.
- Une autre voie de lecture peut ignorer les deux indications : elle rend les mêmes octets, dans un autre ordre.
