# 0045. Garder le pool de fils : `io_uring` mesuré et non adopté

- **Statut** : proposée
- **Date** : 2026-12-21
- **Tickets et PR liés** : #174, #233 ; confirme l'ADR 0013

## Contexte

L'ADR 0013 avait écarté `io_uring` sans le mesurer : au plus quelques experts manquent par couche. #174 demande de le
mesurer contre le pool de fils, avec les fichiers et les tampons enregistrés et l'attente active. La voie
([lm.reads.uring](../../src/core/ReadsUring.cppm)) est écrite sur les appels système, sans `liburing` : aucune dépendance.

## Décision

Le moteur garde le pool de fils. La voie `io_uring` reste dans le banc de lecture, où elle se remesure sur une autre
machine ; aucun réglage ne la branche sur le moteur, et la course de bout en bout demandée n'a pas été faite, faute de
gain sur les lectures elles-mêmes.

## Mesures

Ryzen 9 3900X, NVMe PCIe 4.0 Lexar NM1090 PRO (ext4), Linux 7.0.0, Mistral 5 Nano, `--read-benchmark`, trois courses par
ligne, attente d'une rafale en millisecondes (médiane des trois courses).

| Motif | Voie | p50 | p95 | p99 | Processeur |
|---|---|---:|---:|---:|---:|
| Synthétique, 2000 rafales, 10 ms | pool | 1,66 | 1,82 | 2,35 | 2,1 s |
| | `uring` | 1,80 | 2,08 | 3,08 | 2,0 s |
| | `uring-sqpoll` | 1,69 | 2,05 | 3,09 | 23,6 s |
| Synthétique, 2000 rafales, sans pause | pool | 1,64 | 1,79 | 2,39 | 1,7 s |
| | `uring` | 1,71 | 1,87 | 2,07 | 1,5 s |
| | `uring-sqpoll` | 1,66 | 1,87 | 3,05 | 3,1 s |
| Course enregistrée (964 lectures) | pool | 0,70 | 1,85 | 5,29 | 0,54 s |
| | `uring` | 0,69 | 1,97 | 5,24 | 0,53 s |
| | `uring-sqpoll` | 0,70 | 1,96 | 5,39 | 14,8 s |

Avec 24 fils occupant le processeur (une course, synthétique, 10 ms) : p50 1,89 pour le pool et `uring`, 3,01 pour
`uring-sqpoll`.

- **Tampons enregistrés** (`uring-fixed`) : non mesurés. L'enregistrement de l'arène échoue avec la limite de mémoire
  verrouillée par défaut de cette machine (`ulimit -l` : 8 Mio) ; la relever demande les droits d'administrateur.
- **Attente active sur la complétion** (`IORING_SETUP_IOPOLL`) : non pris en charge ici, le pilote NVMe n'a pas de file
  d'interrogation (`nvme.poll_queues=0`).
- Une lecture isolée de 1,7 s est apparue avec `uring` comme avec les fichiers projetés : elle ne dépend pas de la voie.

## Alternatives écartées

- **Brancher la voie derrière un réglage** : un chemin de plus à maintenir et à essayer, sans gain mesuré.
- **`liburing`** : une dépendance pour quelques appels.

## Conséquences

À revoir avec un disque ou un système de fichiers où le pool n'atteint pas le débit, avec une limite de mémoire
verrouillée qui permet les tampons enregistrés, ou quand des lectures anticipées gardent la file pleine.
