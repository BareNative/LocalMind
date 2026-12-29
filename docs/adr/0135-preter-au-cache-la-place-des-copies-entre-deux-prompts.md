# 0135. Prêter au cache, entre deux prompts, la place réservée aux copies

- **Statut** : proposée
- **Date** : 2026-12-28
- **Tickets et PR liés** : #424 ; complète les ADR [0125](0125-copier-d-avance-les-experts-probables-du-bloc-suivant.md) et [0134](0134-copier-les-experts-par-les-moteurs-de-copie.md)

## Contexte

La lecture d'un prompt réserve 224 ou 416 emplacements d'experts sur la carte aux copies faites d'avance. Ils ne servaient à rien pendant la génération, qui gardait donc moins d'experts et ralentissait : les deux ADR laissaient ce point à faire.

## Décision

- **Une fois le prompt lu, le cache d'experts s'étend sur ces emplacements.** Au prompt suivant, il ne rend que ce que son plus grand bloc utilisera : quelques-uns pour un message court, tous à partir de 2 048 jetons.
- **Un expert entré dans un emplacement prêté garde sa copie en mémoire vive.** Le rendre consiste à l'oublier, sans rien recopier. Si cette copie a disparu entre-temps, l'expert est relu quand on le demande, comme tout expert absent.
- **Le changement de taille est un événement des enregistrements de routes** (`resize`), pour qu'ils restent rejouables.
- Avant de copier d'avance, la carte attend la fin des experts qu'elle garde après une génération : ils peuvent viser le même emplacement, depuis une autre file.

Seul change l'endroit où un expert est lu, jamais ce qui est calculé.

## Mesures

Radeon AI PRO R9700, Ryzen 9 3900X, Mistral 5 Nano, les deux versions en alternance, une course par ligne, sur une machine occupée par ailleurs. Les trois premières lignes et la dernière génèrent 256 jetons, le prompt long 64.

| Prompt | Lecture avant (jetons/s) | Lecture après | Génération avant | Génération après |
|---|---:|---:|---:|---:|
| Code, 2 077 jetons | 917 | 922 | 54,5 | 58,6 |
| Prose, 2 077 jetons | 915 | 903 | 49,8 | 52,3 |
| Français, 2 077 jetons | 913 | 912 | 54,6 | 57,4 |
| Prose, 11 439 jetons | 807 | 813 | 50,8 | 51,1 |
| Code, sans les moteurs de copie | 836 | 863 | 53,8 | 56,5 |

Les réponses sont les mêmes.

## Alternatives écartées

- **Échanger ces experts avec la mémoire vive, comme les autres** : les rendre demanderait de recopier jusqu'à 1,4 Go au début du prompt suivant.
- **Rendre toute la place à chaque prompt** : un message de quelques mots viderait des centaines d'emplacements pour en utiliser une poignée.

## Conséquences

- La taille du cache varie : `expertSlots` donne celle du chargement, `cacheSlots`, dans les statistiques, celle du moment.
- Un enregistrement de routes qui contient `resize` ne se rejoue pas avec une version plus ancienne.
