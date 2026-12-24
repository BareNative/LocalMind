# 0089. Mesurer les liens d'une carte pendant qu'elle calcule

- **Statut** : proposée
- **Date** : 2026-12-24
- **Tickets et PR liés** : #196, #194 ; complète l'ADR 0047

## Contexte

La sonde mesure les copies entre l'hôte et une carte au repos, à côté du processeur, du disque et du trafic inverse. L'ADR 0047 notait ce qui manquait : le calcul de la carte elle-même.
C'est pourtant l'état courant. Un expert absent de la carte y monte pendant qu'elle calcule la suite.

## Décision

- **Une charge de plus, `deviceCompute`** : des produits de matrice en boucle sur la même carte, dans un second périphérique logique. Elle s'ajoute à côté de `compute`, qui reste celle
  des fils du processeur.
- **La charge passe par `lm.compute`** et ses noyaux, pas par un shader propre à la sonde. Le module `lm.hw` ne dépend toujours pas de `lm.compute` : la façade lui donne la charge.
- **Une charge qui ne démarre pas n'a pas de mesure.** Le lien sous cette charge est alors inconnu, comme pour les autres.

Sur la Radeon AI PRO R9700 (RADV), un expert de 3 456 Kio :

| Sens | Au repos, médiane (p95) | Carte occupée, médiane (p95) |
|---|---:|---:|
| Vers la carte | 206 µs (224) | 729 µs (994) |
| Depuis la carte | 199 µs (270) | 750 µs (775) |

## Alternatives écartées

- **Mesurer pendant une génération** : il faudrait un modèle, et la charge changerait avec lui.
- **Soumettre les produits dans la file des copies de la sonde** : la mesure compterait l'ordre des soumissions choisi par la sonde.

## Conséquences

- Le temps mesuré comprend l'attente de la carte, pas seulement le débit du bus. C'est ce que paie une copie qui attend sa fin.
- `--bench` dure un peu plus longtemps et prend 32 Mio de plus sur la carte, avec les tampons du second périphérique.
- Le planificateur ne lit pas encore cette valeur.
- Le relais entre deux cartes sous charge reste à mesurer sur une machine qui en a deux.
