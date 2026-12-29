# 0114. Demander l'arène des experts quand la mémoire le permet

- **Statut** : proposée
- **Date** : 2026-12-28
- **Tickets et PR liés** : #408 ; remplace, pour les cartes dédiées, le défaut de l'[ADR 0100](0100-prendre-l-arene-des-experts-dans-la-memoire-du-pilote.md)

## Contexte

L'ADR 0100 a laissé les fichiers projetés par défaut, parce que l'arène du pilote n'apportait rien à la génération. Depuis, la carte calcule elle-même les
experts qu'elle y lit (ADR 0101), lit les prompts par blocs de 2 048 jetons grâce à elle (ADR 0109) et garde les experts qu'elle vient de lire (ADR 0113). Sans
`--expert-ram`, personne n'en profite : le moteur lit les prompts deux fois moins vite qu'il ne le peut.

## Décision

- **Le planificateur demande l'arène** (`Plan::deviceArenaBytes`) quand une carte dédiée tient le tronc mais pas tous les experts, que tous tiennent en mémoire, et que
  le lien de la carte est plus rapide que le calcul des experts par le processeur.
- **Elle tient tous les experts**, ou, si la mémoire manque, ceux que la carte n'a pas et un huitième de plus.
- **Un quart de la mémoire disponible reste libre**, car celle-ci ne peut pas être paginée. Sinon, les fichiers restent projetés.
- **Le moteur ne prend cette arène que dans la mémoire du pilote** (`LoadOptions::expertArenaForDevice`). Si le pilote la refuse, les fichiers restent projetés, au lieu d'une arène du processus qui n'apporterait rien.
- **Il la rend quand la carte n'y lit pas** (`Device::releaseHostBlocks`), parce qu'elle n'en atteint pas les blocs ou que la mesure du chargement choisit le processeur.
- Le réglage `expertRamGiB` (`--expert-ram`) l'emporte toujours ; `0` rend les fichiers projetés. Il en va de même quand `missingExperts` demande le processeur ou
  quand les experts sont calculés en entiers.

## Mesures

Radeon AI PRO R9700, Ryzen 9 3900X, 92 Gio de mémoire dont environ 77 disponibles, Mistral 5 Nano, 256 jetons générés, aucun réglage de placement, le même profil d'experts au départ de chaque course.
« Avant » : une course par texte. « Après » : trois courses en français, deux pour la prose et deux pour le code.

| | Avant | Après |
|---|---|---|
| Lecture du prompt (jetons/s) | 116 à 118 | 255 à 271 |
| Génération, français (jetons/s) | 29,0 | 36,1 à 36,6 |
| Génération, prose | 29,5 | 36,4 et 36,5 |
| Génération, code | 29,1 | 36,2 et 36,4 |
| Chargement, préchauffage compris | 12 à 14 s | 21 à 31 s |

Deux courses sont écartées, à 27,6 jetons/s en français et 32,4 en prose : une analyse de code occupait le processeur au même moment.

Le texte n'est pas celui d'avant : la carte et le processeur n'additionnent pas dans le même ordre (ADR 0035, ADR 0101).

## Alternatives écartées

- **Garder les fichiers projetés et le dire dans la documentation** : le meilleur réglage resterait inconnu de presque tous.
- **Une arène du processus quand le pilote refuse la sienne** : la carte n'y lit pas les experts, et l'ADR 0100 n'y a mesuré aucun gain.
- **Mesurer les deux voies au chargement avant de choisir** : il faudrait prendre l'arène pour la mesurer, puis la rendre. Le débit du lien et celui du processeur suffisent à choisir.

## Conséquences

- LocalMind verrouille environ 45 Gio de mémoire vive tant que Nano est chargé sur une telle machine. Les autres programmes disposent du quart restant.
- Le chargement est plus long d'une dizaine de secondes ; dans l'interface, le préchauffage se fait en arrière-plan.
- Une machine de 64 Gio obtient l'arène réduite, sans ce que l'ADR 0113 demande.
