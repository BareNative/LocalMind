# 0027. Garder le SSD éveillé pendant que des experts sont demandés

- **Statut** : proposée
- **Date** : 2026-12-20
- **Tickets et PR liés** : #3

## Contexte

L'[ADR 0013](0013-lectures-directes-des-experts.md) laissait un écart : sous Linux, le SSD donnait pendant la génération bien
moins que ce que mesure la sonde. Une couche n'a que deux ou trois experts absents, et le mixer sépare ces rafales.

Un banc d'essai jetable reproduit l'écart hors du moteur (deux lectures directes de 3,3 Mo à la fois, puis une pause ; NVMe
PCIe 4.0 Lexar NM1090 PRO, Ryzen 9 3900X) :

| Avant chaque rafale | Débit |
| --- | --- |
| Pause de 0 à 4 ms | 4,7 à 5,4 Go/s |
| Pause de 5 ms et plus | 2,0 à 2,5 Go/s |
| Pause de 10 ms, le fil principal en attente active | 2,5 Go/s |
| Pause de 10 ms, une lecture de 4 Kio toutes les 2 ms | 5,2 à 5,6 Go/s |

Occuper le processeur ne change rien, lire un bloc de temps en temps supprime l'écart : c'est le disque qui s'endort, après
environ 5 ms sans lecture. Découper chaque expert en 4 ou 8 lectures ne change rien.

## Décision

Sous Linux, quand l'arène est ouverte en lectures directes, un fil lit un bloc de 4 Kio des experts toutes les 2 ms tant
qu'un expert a été demandé dans les 500 dernières millisecondes. Il n'en commence aucune pendant la lecture d'un expert ;
celle qui est en cours quand une demande arrive n'est pas attendue (0,07 ms en médiane). Ces lectures ne sont pas comptées
dans les figures du SSD. Un périphérique qui ne sert aucun de ses huit premiers blocs en 2 ms (disque à plateaux) est laissé
tranquille.

## Alternatives écartées

- Désactiver les états d'économie d'énergie du disque (APST) : un réglage du système, qui demande les droits d'administrateur.
- Un fil en attente active : il occupe un cœur, et ce n'est pas le réveil du processeur qui coûte.
- Lire les experts d'avance, couche suivante comprise : le routeur d'un bloc a besoin de la sortie du précédent
  ([ADR 0015](0015-experts-lances-avant-le-melangeur.md)).

## Conséquences

Pendant la génération, le disque reçoit jusqu'à 500 petites lectures par seconde et ne se met pas au repos : il consomme
davantage, ce qui n'a pas été mesuré. Windows et macOS gardent leur comportement, faute de mesure : la machine Windows de
l'ADR 0013 atteignait déjà 80 à 95 % de sa sonde.

## Mesures

Mistral 5 Nano, `--run`, température 0, 200 tokens, Radeon AI PRO R9700, `develop` et ce changement en alternance. Le débit est
celui des courses sans blocage (voir plus bas).

| Série (NM1090 PRO) | Débit SSD, `develop` | Débit SSD, fil d'entretien | tokens/s, `develop` | tokens/s, fil d'entretien |
| --- | --- | --- | --- | --- |
| Arène de 8 Gio | 0,6 à 0,9 Go/s | 4,5 à 4,8 Go/s | 12,3 à 13,1 | 14,2 à 14,6 |
| Arène de 4 Gio | 0,8 à 1,0 Go/s | 4,8 à 4,9 Go/s | 11,9 à 13,0 | 14,2 à 14,6 |
| Arène de 8 Gio, plus tard (trois fois moins de lectures) | 0,5 à 0,7 Go/s | 1,3 à 4,8 Go/s | 13,3 à 14,6 | 14,6 à 15,0 |

Les fichiers projetés donnent 14,6 à 15,0 tokens/s sur cette machine, dont la mémoire tient tout le modèle. Dans la dernière
série, les courses les plus lentes du fil d'entretien sont aussi celles où le système relisait le plus de pages depuis le swap,
placé sur le même disque ; huit courses ne suffisent pas à l'affirmer.

Sur un RAID 0 de deux Lexar NM790, le débit passe de 1,5-2,3 à 5,2-5,5 Go/s, sans effet sensible sur les 15 tokens/s. Le banc
d'essai n'y montre pourtant presque aucun coût des pauses (7,6 Go/s jusqu'à 10 ms, 6,9 à 30 ms) : la cause de la lenteur de
`develop` sur ce volume n'est pas expliquée.

La sonde donnait 6,6 Go/s avec huit lectures en parallèle sur le NM1090 PRO : le meilleur débit en génération en atteint
68 à 74 %, contre 55 à 59 % dans l'ADR 0013. Les chiffres de `develop` mesurés ici sont plus bas que ceux de l'ADR 0013 ;
la raison n'en est pas établie.

**Blocages non expliqués.** Sur le NM1090 PRO, une lecture isolée dure parfois 1,7 s, le fil attendant le périphérique
(`blk_io_schedule`), avec comme sans le fil d'entretien : 6 courses sur 16 dans la première série à 8 Gio, aucune dans la
seconde, aucune sur le RAID 0, où il y avait moins de lectures. Le banc d'essai ne l'a pas reproduit sur 12 000 rafales.
