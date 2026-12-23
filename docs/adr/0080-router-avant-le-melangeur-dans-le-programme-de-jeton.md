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

Sans le fil auxiliaire (`--no-prefetch`), l'ordre d'avant est gardé : c'est la configuration à laquelle celle-ci se compare.

Aucune arithmétique ne change, seul l'ordre d'étapes indépendantes : un scénario vérifie que les deux ordres donnent les mêmes
logits, bit pour bit, et manquent les mêmes experts.

## Alternatives écartées

- **Laisser le mélangeur tourner dans le programme arrêté**, en ne levant le drapeau qu'après lui. L'hôte n'apprend l'arrêt qu'à la
  fin du programme : rien ne se recouvre.
- **Calculer les experts absents avant de soumettre la suite**, en un seul programme de reprise. C'est un programme de moins par
  arrêt, mais la carte attend l'hôte comme avant.
- **Garder la fin du programme enregistrée d'un arrêt à l'autre.** L'enregistrement coûte 0,6 ms par programme, soit un dixième de
  la génération : c'est le gain qui reste à prendre. Il demande que le périphérique sache reprendre un programme à un bloc donné,
  ce qu'aucun backend ne sait faire.

## Conséquences

Protocole apparié (`docs/inference/mesures.md`), Nano sur la R9700, niveau `quick`, dix paires, `--against prefetch=off` : avec
l'ordre d'avant, l'écart médian entre deux jetons est 1,165 fois plus long (intervalle à 95 % : 1,141 à 1,186), le 95e centile
1,376 fois (1,338 à 1,419), et le temps par jeton, prompt compris, 1,045 fois (1,034 à 1,058). La lecture du prompt ne change pas
(0,996, de 0,981 à 1,009). Le protocole rejette donc `prefetch=off`.

Ce que cela coûte : un programme de plus par arrêt, donc près de deux fois plus de programmes par jeton (17 à 19 contre 9 à 11). Le
second est petit, mais chacun reste une soumission et une attente.

Les réponses de Nano sur cette carte ne sont pas les mêmes d'une course à l'autre, avec l'un ou l'autre ordre (ADR 0075) : le nombre
d'experts absents varie donc d'une course à l'autre, et les deux ordres ne se comparent que sur plusieurs paires.

Quand la carte tient tous les experts, rien ne s'arrête et rien ne change : un programme par jeton.
