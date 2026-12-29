# 0092. Reprendre un jeton avec la projection de ses experts, et ne pas rejouer les programmes Vulkan

- **Statut** : proposée
- **Date** : 2026-12-24
- **Tickets et PR liés** : #199, #194 ; complète les ADR 0055 et 0080

## Contexte

#199 demande de comparer un et deux programmes en vol, de réutiliser les commandes enregistrées, et de garder le chemin le plus simple quand le
recouvrement ne rapporte rien. Avant d'écrire l'un ou l'autre, nous avons mesuré ce qu'ils pourraient reprendre au plus.

Mistral 5 Nano, Radeon AI PRO R9700 (RADV), 100 jetons générés à température 0, `--vram 26` et un profil d'experts figé (2 754 experts absents de la
carte). Un jeton prend de 35 à 37 ms :

| Poste, par jeton | Nombre | Temps |
|---|---:|---:|
| Attente des programmes | 30 | 21 ms |
| Enregistrement et envoi, programmes et lots d'experts | 43 | 4,4 à 4,7 ms |
| Attente des soumissions immédiates | 20 | 4,5 ms |
| Reste de l'hôte, dont les experts absents | | 5,5 ms |
| Carte sans rien à faire (recoupe les lignes précédentes) | | 9,3 à 9,8 ms |

Des 20 soumissions immédiates, 13 étaient la projection de sortie des experts que l'hôte vient de calculer, attendue seule juste avant le programme
qui reprend le jeton.

## Décision

**Le programme qui reprend un jeton commence par cette projection.** L'hôte s'arrête à la norme de la somme des experts et l'envoie avec la suite. Le chemin
par sous-couche garde sa soumission. Aucune arithmétique ne change.

**Les programmes Vulkan restent enregistrés à chaque envoi, un seul en vol**, avec le fil auxiliaire de l'ADR 0080 pour seul recouvrement.

## Mesures

Cinq paires alternées, sous les mêmes conditions. Toutes les courses donnent le même texte, les mêmes experts absents et le même nombre de programmes :

| Paire | Avant, jetons/s | Après, jetons/s | Rapport |
|---|---:|---:|---:|
| 1 | 27,4 | 29,3 | 1,07 |
| 2 | 28,4 | 29,0 | 1,02 |
| 3 | 26,7 | 27,7 | 1,04 |
| 4 | 26,2 | 28,6 | 1,09 |
| 5 | 28,2 | 28,8 | 1,02 |

Il reste 6 soumissions immédiates par jeton : la tête et les copies vers le cache. Sans le fil auxiliaire, × 1,02 et × 1,03 en deux paires. Avec HIP, dont
les soumissions coûtent moins, aucun écart visible en deux paires (22,5 et 22,6 jetons/s).

Le recouvrement déjà en place, lui, se mesure : 28,3 et 28,6 jetons/s avec le fil auxiliaire, 24,3 et 24,1 sans.

## Alternatives écartées

- **Rejouer des commandes déjà enregistrées.** Un programme de 95 à 130 étapes prend 42 à 73 µs à enregistrer et 21 à 25 µs à envoyer, et l'envoi resterait dû.
  Le rejeu reprendrait donc au plus 1,7 ms par jeton, moins de 5 %, si aucun programme n'était jamais à refaire. Or un programme dépend de l'endroit
  où le jeton s'est arrêté, de la taille de la fenêtre et de la position des caches d'attention.
- **Deux programmes en vol.** Le suivant dépend toujours du précédent : du choix des experts ou de ce que l'hôte en calcule. Seul son enregistrement pourrait se
  faire pendant que la carte travaille, soit le même plafond, contre un second tampon de commandes, deux tampons de transfert et leurs barrières.
  L'ADR 0055 a déjà mesuré que recouvrir les copies vers le cache ne rapporte rien. Ces deux plafonds sont des calculs, pas des essais.
- **Sémaphores de timeline.** Ils servent à enchaîner des soumissions en vol. Sans elles, une fence suffit.

## Conséquences

Le gain vient d'une attente retirée, pas d'un parallélisme ajouté. À revoir sur une carte ou un pilote dont l'enregistrement coûte nettement plus cher, ou si
un programme pouvait passer un arrêt sans l'hôte. Le temps qui reste à prendre est celui des experts absents, que l'hôte calcule.
