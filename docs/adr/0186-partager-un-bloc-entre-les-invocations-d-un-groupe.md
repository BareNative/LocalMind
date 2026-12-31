# 0186. Partager un bloc entre les invocations d'un groupe

- **Statut** : proposée
- **Date** : 2027-01-01
- **Tickets et PR liés** : #403, #505 ; prolonge les ADR [0115](0115-partager-dans-un-groupe-ce-qui-n-est-pas-une-somme.md) et [0143](0143-attendre-moins-dans-l-attention-et-le-routeur.md)

## Contexte

Nous avons chronométré chaque intervalle entre deux barrières d'une passe de génération, avec une version d'essai. Dans les couches à attention creuse, deux petites étapes prenaient 31 et 22 µs, contre 2 à 5 µs pour les autres : le rangement d'une ligne dans le cache FP8 (`fp8_rows`) et l'arrondi de la requête de l'indexeur (`fake_quant_blocks`). Une seule invocation y traitait un bloc entier de 256 valeurs, une ou seize à la fois, deux fois de suite : la carte attendait sa mémoire autant de fois, l'une après l'autre.

## Décision

- **Un groupe de 64 invocations se partage un bloc**, quatre valeurs chacune, ou plusieurs blocs s'ils ont moins de 256 valeurs.
- **Le maximum du bloc se fait par une opération atomique** en mémoire partagée. Un maximum ne dépend pas de l'ordre : les bits ne changent pas.
- **Les valeurs lues restent dans les registres** pour l'arrondi, jusqu'à 1 024 par bloc. Au-delà, elles sont relues.

## Mesures

Radeon AI PRO R9700, Ryzen 9 3900X. Le banc `stepSpeed`, une course, avec la même empreinte des bits avant et après :

| Étape | Avant (µs) | Après |
|---|---:|---:|
| `fp8Rows`, 4 096 blocs de 128 | 14,1 | 4,3 |
| `fp8Rows`, 2 blocs de 128 | 11,4 | 2,3 |
| `fp8Rows`, un bloc de 256 | 40,5 | 2,3 |
| `fakeQuantFp8`, 2 blocs de 256 | 66,7 | 2,2 |
| `fakeQuantFp8`, 512 blocs de 256 | 83,3 | 2,9 |

Mistral 5 Nano, réglages par défaut, 256 jetons, trois courses de chaque version en alternance, mêmes réponses :

| Prompt | Génération avant (jetons/s) | Après |
|---|---:|---:|
| `prose-short` | 90,1 ; 89,3 ; 87,5 | 92,1 ; 90,9 ; 89,5 |
| `code-short` | 97,0 ; 98,0 ; 97,6 | 99,6 ; 101,2 ; 100,7 |
| `french-short` | 104,7 ; 103,8 ; 104,7 | 106,3 ; 107,5 ; 106,9 |
| `code-long` | 96,2 ; 97,6 ; 95,8 | 101,2 ; 99,3 ; 99,7 |

La lecture des prompts ne change pas. Aucune autre carte n'a été essayée.

## Alternatives écartées

- **Lire plus de positions à la fois dans la moyenne de l'attention creuse** (64 ou 128 au lieu de 32) : deux à cinq fois plus lent sur le banc. Séparer la lecture des codes du calcul : 30 % plus lent pour un jeton seul.

## Conséquences

- Ces formes ne dépendent d'aucun réglage, comme celles de l'ADR 0143 : il y a moins d'attentes pour autant de calcul, et la moitié des lectures.
- L'arrondi par blocs refuse un bloc qui n'est pas un multiple de quatre valeurs, comme le rangement des lignes le faisait déjà.
