# 0091. Envoyer en une fois les experts d'un morceau de prompt

- **Statut** : proposée
- **Date** : 2026-12-24
- **Tickets et PR liés** : #309, #305 ; complète les ADR 0015 et 0076

## Contexte

Un prompt se lit par morceaux de 32 jetons. Les produits du tronc y prennent déjà tous les jetons ensemble (ADR 0076), mais chaque couche d'experts
traitait encore les jetons un par un : une soumission pour le routeur, une pour les experts présents sur la carte, une pour la projection de sortie,
chacune attendue avant la suivante. Un morceau faisait donc 96 allers-retours par couche. Le processeur ne commençait les experts absents
qu'après le dernier.

Mistral 5 Nano sur une Radeon AI PRO R9700, prompt de 448 jetons : les experts routés prenaient plus de la moitié du temps de lecture.

## Décision

**Une couche d'experts envoie son morceau en trois soumissions.**

1. Les produits du routeur et de la projection latente, pour tous les jetons.
2. Les experts présents sur la carte, dans un programme de 32 jetons au plus : une étape `routedProducts` par jeton, chacune avec ses propres lignes de
   la mémoire de travail. Le programme n'est pas attendu tout de suite : **le processeur calcule les experts absents pendant qu'il tourne**.
3. La projection de sortie, pour tous les jetons.

L'hôte choisit les experts, comme avant, avec les noyaux de la référence. Les remplacements dans le cache d'experts restent décidés jeton par jeton, à la fin.
Aucune arithmétique ne change.

La place des experts d'un morceau est celle que les autres sous-couches réservent déjà sur Nano. Si le budget ne la permet pas, ou avec les experts
entiers (que les programmes ne savent pas calculer), les jetons envoient leurs experts un par un, comme avant.

## Alternatives écartées

- **Router sur la carte**, dans le même programme que les experts : une soumission de moins par couche. Mais les poids des experts viendraient de la
  sigmoïde de la carte, dont les bits ne sont pas ceux de l'hôte.
- **Regrouper les jetons par expert sur la carte**, comme le processeur le fait : un nouveau shader, pour des poids que la carte lit déjà vite.

- **Fondre la récurrence GDP d'un morceau**, que #309 demandait aussi. Deux essais aux bits inchangés, contre cette version, sur le même prompt. Convoluer un
  jeton pendant la récurrence du précédent et rassembler les portes à la fin (une barrière par jeton au lieu de trois) : × 1,00 à 1,03 en quatre paires.
  Boucler sur les jetons dans `gdp_recur.comp`, en une seule étape : × 1,01 et × 1,02 en deux paires. Le mélangeur entier ne prend plus que 1,5 s des 4,7 s
  de lecture, et surtout dans ses produits. Le gain ne paie ni la place en plus ni un second noyau à tenir sur quatre backends.

## Conséquences

Nano sur la R9700 (RADV, Mesa 26.2.4), prompt de 448 jetons par morceaux de 32, deux binaires en alternance, six paires après une de chauffe, médianes :

| | Avant | Après |
|---|---:|---:|
| Lecture du prompt | 59,1 jetons/s | 94,1 jetons/s |
| Dont experts routés | 4,2 s | 2,4 s |

Le rapport d'une paire va de 1,53 à 1,63, et les douze textes sont les mêmes. Ce n'est pas le protocole apparié : aucun réglage ne sépare les deux.

Avec HIP, dont les soumissions coûtent moins, le gain est plus petit : × 1,10 et × 1,14 en deux paires (de 47,4 à 53,1 jetons/s).

La génération, qui se fait un jeton à la fois, ne passe pas par là.
