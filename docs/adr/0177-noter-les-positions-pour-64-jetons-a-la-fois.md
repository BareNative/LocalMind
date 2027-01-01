# 0177. Noter les positions pour 64 jetons à la fois

- **Statut** : proposée
- **Date** : 2026-12-31
- **Tickets et PR liés** : #432, #403 ; suit l'[ADR 0176](0176-garder-plus-de-positions-sur-la-carte.md) et l'[ADR 0167](0167-lancer-ensemble-les-pas-des-jetons-d-un-prompt.md), applique l'[ADR 0170](0170-choisir-chaque-optimisation-selon-le-materiel.md)

## Contexte

Dans une couche d'attention creuse, chaque jeton note toutes les positions déjà lues, puis garde les 2 048 meilleures. Ce travail croît comme le carré du prompt. Sur 103 041 jetons, il prenait 24 des 74 s de lecture : 18,5 pour les notes, 5,7 pour le tri. Les jetons d'un morceau partaient déjà dans un seul lancement (ADR 0167), mais chacun relisait et redécodait les mêmes clés.

## Décision

- **Un second noyau, `indexer_scores_shared.comp`** : un groupe de travail note 16 positions pour 64 jetons. Chaque clé est lue et décodée une fois pour tous.
- **Les mêmes bits** : les sommes d'un jeton gardent leur ordre et ne dépendent pas des jetons voisins. Le premier noyau reste, et sert de référence.
- **La carte choisit** : au chargement, le moteur mesure les deux voies avec 64, 32 et 16 jetons, et retient le plus petit nombre où le partage gagne (`sharedKeysFrom`). `LOCALMIND_SHARED_KEYS_FROM` l'impose ; 0 l'interdit.
- **Le premier histogramme du tri se fait d'abord dans le groupe de travail.** Il range les scores par exposant : presque tous tombaient sur deux ou trois compteurs, que 64 invocations se disputaient. Le résultat est un compte, donc le même.

## Mesures

Radeon AI PRO R9700, Mistral 5 Nano, temps de la carte pour tout le prompt :

| Prompt | Notes avant | Après | Tri avant | Après |
|---|---:|---:|---:|---:|
| 39 155 jetons | 2,75 s | 0,90 s | 0,57 s | 0,32 s |
| 103 041 jetons | 18,5 s | 5,8 s | 5,7 s | non mesuré |

Premier jeton par l'API, une course chacun, avec le nouveau tri des deux côtés et les mêmes réponses :

| Prompt | Clés relues par chaque jeton | Partagées |
|---|---:|---:|
| 2 077 jetons | 1,18 s | 1,16 s |
| 11 439 jetons | 6,03 s | 5,87 s |
| 103 041 jetons | 69,8 s | 57,0 s |

Mesure au chargement sur 8 192 positions : 0,091 ms contre 0,191 avec 64 jetons, 0,081 contre 0,089 avec 32, 0,080 contre 0,039 avec 16. Le moteur partage donc à partir de 32 jetons.

## Alternatives écartées

- **8 ou 32 positions par groupe** : 1,39 et 2,09 s de notes sur 39 155 jetons, contre 0,90 avec 16.
- **Réunir les additions du tri par les opérations de sous-groupe** : 0,30 s contre 0,32, mais tous les pilotes ne les ont pas.
- **Les matrices coopératives** : elles changent l'ordre des sommes, donc parfois les positions choisies.

## Conséquences

- Pendant la génération, un jeton note toujours seul.
- Le noyau partagé demande au plus quatre têtes et des clés d'un multiple de 16 valeurs ; sinon, l'ancien sert.
- Vulkan seulement. Une seule carte a été mesurée.
