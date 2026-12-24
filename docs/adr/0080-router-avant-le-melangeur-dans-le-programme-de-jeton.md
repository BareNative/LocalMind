# 0080. Router avant le mélangeur dans le programme de jeton entier

- **Statut** : proposée
- **Date** : 2026-12-24
- **Tickets et PR liés** : #308, #305 ; complète les ADR 0015 et 0018

## Contexte

Le routeur d'un bloc et ses experts lisent l'entrée du bloc, avant le mélangeur. L'ADR 0015 s'en sert dans le chemin par sous-couche.
Le programme de jeton entier (ADR 0018) ne le faisait pas : il enregistrait le routeur après le mélangeur. Quand un expert choisi
n'était pas sur la carte, le programme s'arrêtait, l'hôte routait à nouveau par une soumission à lui, calculait les experts manquants
pendant que la carte attendait, puis un programme reprenait au feed-forward du bloc.

Mistral 5 Nano sur une Radeon AI PRO R9700 (RADV, une ligne par groupe), 6 892 emplacements d'experts pour 14 336, 120 jetons
générés à température 0, avant ce changement :

| Poste | Temps | Par jeton |
|---|---:|---:|
| Génération | 6,5 s | 54 ms |
| Programmes soumis | 1 161 à 1 335 | 9,7 à 11,1 |
| Experts absents de la carte | 1 358 à 2 574 | 11 à 21 |
| Attente des programmes | 3,4 ms par programme | |
| Enregistrement des programmes | 0,6 ms par programme | |
| Experts calculés par l'hôte, la carte à l'arrêt | 0,78 à 0,93 s | 6,5 à 7,7 ms |
| Routage refait par l'hôte | 0,13 à 0,15 s | 1,1 à 1,3 ms |

Un jeton s'arrête donc dix fois, et la carte ne fait rien pendant que l'hôte calcule.

## Décision

Avec le fil auxiliaire des experts (le réglage `prefetch`, actif par défaut), le programme de jeton entier enregistre, pour chaque
bloc, le routeur et les experts **avant** le mélangeur.

- Un expert absent est connu avant le mélangeur : le programme s'arrête là.
- L'hôte ne route plus. Il prend le choix de la carte, lui donne les poids que `expertWeights` en tire et l'entrée latente que la
  carte a calculée : ce que `route()` aurait rendu.
- Le fil auxiliaire calcule les experts absents **pendant** qu'un petit programme fait tourner sur la carte le mélangeur du bloc et
  son expert partagé, qui ne dépendent pas d'eux.
- Le programme suivant reprend à l'addition des experts routés. Les flux du bloc restent sur la carte entre les deux.

Un programme n'enregistre plus tous les blocs qui restent. Quand le jeton précédent s'est arrêté, il en prend environ deux fois ce
qu'un programme a parcouru entre deux arrêts (`2 × blocs / (arrêts + 1)`, deux au moins), et un autre le suit s'il arrive au bout.
Quand le jeton précédent ne s'est pas arrêté, un programme prend tous les blocs, comme avant.

Sans le fil auxiliaire (`--no-prefetch`), l'ordre d'avant est gardé : c'est la configuration à laquelle celle-ci se compare.

Aucune arithmétique ne change, seul l'ordre d'étapes indépendantes : un scénario vérifie que les deux ordres donnent les mêmes
logits, bit pour bit, et manquent les mêmes experts.

## Alternatives écartées

- **Laisser le mélangeur tourner dans le programme arrêté**, en ne levant le drapeau qu'après lui. L'hôte n'apprend l'arrêt qu'à la
  fin du programme : rien ne se recouvre.
- **Calculer les experts absents avant de soumettre la suite**, en un seul programme de reprise. C'est un programme de moins par
  arrêt, mais la carte attend l'hôte comme avant.
- **Garder la fin du programme enregistrée d'un arrêt à l'autre.** Il faudrait que le périphérique sache reprendre un programme à
  un bloc donné, ce qu'aucun backend ne sait faire. Enregistrer moins de blocs prend l'essentiel de ce gain sans rien leur demander.
- **Une fenêtre fixe.** Le nombre d'arrêts d'un jeton va de zéro, quand la carte tient tous les experts, à plus de trente : une
  fenêtre fixe coûterait des programmes dans le premier cas ou des enregistrements dans le second.

## Conséquences

Protocole apparié (`docs/inference/mesures.md`), Nano sur la R9700, niveau `quick`, dix paires, `--against prefetch=off`, sur les
noyaux des ADR 0081, 0082 et 0084 : avec l'ordre d'avant, l'écart médian entre deux jetons est 1,252 fois plus long (intervalle à
95 % : 1,217 à 1,282), le 95e centile 1,207 fois (1,171 à 1,243), et le temps par jeton, prompt compris, 1,043 fois (1,033 à 1,056).
La lecture du prompt ne change pas (0,998, de 0,987 à 1,005). Le protocole rejette donc `prefetch=off`.

Avant ces trois ADR, la même mesure donnait 1,165 (1,141 à 1,186) pour l'écart médian et 1,376 (1,338 à 1,419) pour le 95e centile :
la fenêtre de blocs ci-dessous a été mesurée sur cette base-là, et pas reprise depuis.

La fenêtre de blocs, mesurée à part contre le routage seul, six paires de 120 jetons générés, les deux binaires en alternance et
rien d'autre sur la machine :

| | Jetons par seconde | Écart médian | 95e centile | Programmes |
|---|---:|---:|---:|---:|
| Routage avant le mélangeur | 25,4 à 27,1 (moyenne 26,2) | 34,8 à 37,8 ms | 55,6 à 61,2 ms | 1 070 à 1 386 |
| Avec la fenêtre de blocs | 27,3 à 29,0 (moyenne 28,2) | 33,4 à 34,7 ms | 44,8 à 54,1 ms | 1 185 à 1 566 |

Chacune des six paires va dans le même sens. Ce n'est pas le protocole apparié : aucun réglage ne sépare les deux.

Ce que cela coûte : un programme de plus par arrêt, donc près de deux fois plus de programmes par jeton (17 à 19 contre 9 à 11). Le
second est petit, mais chacun reste une soumission et une attente.

Les réponses de Nano sur cette carte ne sont pas les mêmes d'une course à l'autre, avec l'un ou l'autre ordre (ADR 0075) : le nombre
d'experts absents varie donc d'une course à l'autre, et les deux ordres ne se comparent que sur plusieurs paires.

Quand la carte tient tous les experts, rien ne s'arrête et rien ne change : un programme par jeton.
