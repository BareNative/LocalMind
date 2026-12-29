# 0105. Calculer les experts de l'hôte par groupes sur HIP, pendant que d'autres sont copiés

- **Statut** : proposée
- **Date** : 2026-12-26
- **Tickets et PR liés** : #430, #424, #403 ; étend à HIP les ADR [0100](0100-prendre-l-arene-des-experts-dans-la-memoire-du-pilote.md), [0101](0101-calculer-les-experts-absents-sur-la-carte.md) et [0102](0102-lire-les-prompts-par-grands-morceaux.md)

## Contexte

Vulkan lit les prompts par grands morceaux : chaque expert est calculé une fois pour tous les jetons qui le demandent, et ceux que le cache n'a pas passent par une zone de transit.
HIP refusait ces programmes. Le processeur y calculait les experts absents, et un prompt de 2 077 jetons attendait son premier jeton 43 s, contre 20 avec Vulkan.

## Décision

- **L'arène des experts est prise en mémoire verrouillée** (`hipHostMalloc`), découpée comme les arènes de la carte. Un expert de l'hôte a donc un numéro d'emplacement, et les noyaux des ADR
  0101 et 0102 le trouvent comme les autres.
- **Un flux pour les copies, un pour les produits.** La zone de transit a deux moitiés de seize experts, au plus. Pendant que les produits lisent l'une, les copies remplissent l'autre.
- **Deux événements par moitié.** Les produits attendent `filled` ; la copie suivante attend `read`, enregistré après les derniers lecteurs. Une moitié n'est donc jamais réécrite sous
  un calcul, même quand un programme est abandonné et que le suivant part aussitôt.
- **Les experts du cache d'abord**, pendant la première copie.
- **Deux formes de noyau** (`hip/grouped.hip`), parce que les deux matrices d'un expert n'ont pas la même : une ligne pour huit jetons quand les lignes sont courtes (4 096 × 768), deux
  lignes pour quatre jetons quand elles sont longues (768 × 4 096).
- **Les mêmes bits** qu'un jeton seul : mêmes termes, même ordre, quels que soient les jetons du groupe, le morceau et la mémoire où se trouve l'expert.
- **HIP n'annonce ces programmes que s'il peut les tenir.** Sans mémoire verrouillée ou sans place pour la zone, `hostSlot()` ne donne rien et le moteur garde son ancien chemin.
  Avec moins de place, la zone est réduite de moitié jusqu'à deux experts.
- **Une erreur en cours de route attend d'abord les copies**, puis les produits, avant de rendre la mémoire.

## Mesures

Radeon AI PRO R9700, HIP 7.1, 26 décembre 2026, carte au repos.

**Copies et calcul, ensemble ou l'un après l'autre.** Un cache de deux emplacements, 200 experts de la taille de ceux de Nano, tous dans la mémoire de l'hôte, 1 280 usages ; la même zone de
transit, les mêmes copies (668,5 Mo) et les mêmes bits. Médianes de vingt programmes, deux courses à moins de 1 % l'une de l'autre :

| | Copies à côté des produits | Copies entre les produits |
|---|---:|---:|
| Durée du programme | 28,5 ms | 41,1 ms |
| Attente des produits, à l'horloge de la carte | 4,8 ms | 25,3 ms |
| Experts de l'hôte, débit sur tout le programme | 23,4 Go/s | 16,3 Go/s |

```
LOCALMIND_TEST_TIMING=1 build/localmind_tests --exact "HIP computes the experts of the host while it copies others, with the bits of one after the other"
```

`LOCALMIND_EXPERT_COPIES=serial` remet les copies dans le flux des produits, et `timed` mesure leurs attentes (`copyWaitSeconds`, `expertsPassed` dans les rapports) ; `serial,timed` fait les deux.

**Avec le vrai modèle** :

dix tours alternés, `--vram 26 --expert-ram 26`, trois prompts de 2 077 jetons ; médianes, de la plus basse à la plus haute des trois prompts ([protocole, intervalles et données](../inference/comparaison.md)).
« Après » réunit cette ADR et l'ADR 0104. Vulkan vient d'une autre série, faite juste ensuite :

| | HIP avant | HIP après | Vulkan |
|---|---:|---:|---:|
| Lecture (jetons/s) | 42 à 49 | 87 | 123 à 126 |
| Premier jeton | 42,7 à 49,3 s | 23,8 à 24,0 s | 16,5 à 16,9 s |
| Génération (jetons/s) | 21,3 à 21,5 | 23,7 à 25,2 | 27,4 à 30,8 |
| Chargement | 8 s | 23 s | 14 s |

Le rapport des paires, après sur avant, est de 1,79 à 2,09 en lecture et de 1,12 à 1,17 en génération, bornes basses au-dessus de 1. Les [marges de qualité](../inference/qualite.md) ne sont pas tenues : ce n'est
donc pas une victoire déclarée.

HIP reste derrière Vulkan, qui garde le défaut (ADR 0070). Son chargement est plus long : verrouiller 26 Gio prend du temps.

**Les noyaux**, µs par usage d'un expert déjà sur la carte :

| Matrice | Jeton seul | Retenu |
|---|---:|---:|
| 4 096 × 768, huit jetons, une ligne | 12 à 18 | 2,6 |
| 768 × 4 096, quatre jetons, deux lignes | 11 à 15 | 5 |

## Alternatives écartées

- **Une ligne par invocation**, comme `grouped_expert.comp` sous Vulkan : plus lent sur HIP que de partager les colonnes entre les 64 invocations.
- **Huit ou seize jetons par lecture pour la matrice aux lignes longues** : 88 à 93 registres vectoriels à huit jetons, des temps plus longs et moins stables.
- **Un flux par moitié** : les copies partagent déjà tout le lien.
- **Lire les experts dans la mémoire de l'hôte sans copie**, pour un prompt : écarté sur Vulkan (ADR 0102), pour les mêmes raisons.

## Conséquences

- Un prompt et la génération ne dépendent plus, sur HIP, de ce que contient le cache quand la carte calcule tout.
- La zone de transit prend 107 Mo à la carte, déjà comptés dans le budget.
- L'arène devient de la mémoire verrouillée sur HIP aussi : elle ne peut pas être mise en page, et n'est prise que si la machine a de la marge (ADR 0100).
- CUDA, Metal et Direct3D 12 n'annoncent rien de tout cela et gardent leur chemin.
