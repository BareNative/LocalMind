# Lectures des experts

[Architecture](README.md) · [Enregistrement des routes](routes.md) · [Protocole de mesure appariée](mesures.md) ·
[ADR 0013](../adr/0013-lectures-directes-des-experts.md) · [ADR 0048](../adr/0048-voie-de-lecture-separee-de-l-arene.md)

## Banc de lecture

`--read-benchmark` rejoue les lectures d'experts du moteur, sans le charger : quelques experts demandés ensemble, puis une
pause, dans une arène comme celle du moteur ([lm.readbench](../../src/core/ReadBench.cppm)). Il sert à comparer les voies
de lecture sur une machine, pas à prédire les tokens par seconde.

```
localmind --read-benchmark <fichier|dossier|owner/name>                     # motif synthétique : 2 ou 3 experts, 10 ms
localmind --read-benchmark <modèle> --from-routes routes.jsonl              # les demandes d'une course enregistrée
localmind --read-benchmark <modèle> --route direct --load 12 --gap-ms 0     # une voie, processeur occupé, sans pause
```

| Voie | Ce qu'elle fait |
|---|---|
| `direct` | la référence : le pool de fils en lectures directes (ADR 0013) |
| `buffered` | le même pool à travers le cache de pages |
| `mapped` | les fichiers projetés, sans arène : un expert déjà en cache ne coûte pas de lecture |
| `uring` | Linux : `io_uring` en lectures directes, fichiers enregistrés ([ADR 0049](../adr/0049-io-uring-mesure-et-ecarte.md)) |
| `uring-fixed` | la même, arène enregistrée auprès du noyau (limite de mémoire verrouillée) |
| `uring-sqpoll` | la même, un fil du noyau prenant les soumissions |
| `iocp` | Windows : lectures recouvertes sans tampon, complétions prises sur un port |
| `ioring` | Windows 11 : les mêmes lectures en file dans un anneau d'E/S (`IoRing`) |
| `dispatch` | macOS : canaux `dispatch_io` sur des fichiers `F_NOCACHE`, avec une copie depuis les tampons du système |
| `rdadvise` | macOS : le pool à travers le cache, chaque plage annoncée par `F_RDADVISE` |

Sous `--from-routes`, chaque demande relit ce que la course avait lu pour elle, arène vidée entre deux demandes : ce sont
les lectures de la course, sans rejouer sa politique d'arène. Les pauses sont celles de l'enregistrement, bornées à 100 ms ; elles comprennent le temps que la
course a passé à attendre ses propres lectures. `--gap-ms` les remplace.

`iocp`, `ioring`, `dispatch` et `rdadvise` sont compilées et essayées par la CI (octets du fichier, fermeture avec des lectures en
vol). Aucune n'est adoptée : `iocp` et `ioring` ont été mesurées sous Windows ([bilan](lectures-bilan.md#windows),
[ADR 0063](../adr/0063-garder-les-lectures-directes-sous-windows.md)), `dispatch` et `rdadvise` sur un MacBook Air M2
([bilan](lectures-bilan.md#macos), [ADR 0061](../adr/0061-garder-les-lectures-directes-sous-macos.md)).

### Ce qui est rapporté, par voie et par passe

| Champ | Contenu |
|---|---|
| `droppedFromPageCache` | la passe est partie d'un cache de pages vidé des fichiers (première passe) |
| `waitMs` | du `request` à la dernière attente d'une rafale : ce que le moteur subirait |
| `serviceMs` | d'une demande à sa complétion, attente dans la file comprise |
| `restMs` | la pause réellement prise avant chaque rafale |
| `usefulBytes`, `physicalBytes` | poids des experts lus ; octets réellement lus, alignement compris |
| `usefulGBps`, `busySeconds` | débit utile pendant qu'une lecture au moins est en vol |
| `queueDepth` | lectures en vol à chaque demande |
| `cpuSeconds` | temps processeur du programme ; absent avec `--load`, qui le noierait |
| `wakeReads` | lectures qui gardent le SSD éveillé (ADR 0027), hors des autres chiffres ; `--no-keep-awake` les retire. Sous Linux seulement : ailleurs, `keepAwake` du motif est faux |
| `slow` | les lectures de 100 ms et plus, avec leur place dans le fichier |

Après les passes, chaque expert demandé est comparé octet pour octet à une lecture ordinaire du fichier (`bytesEqual`) ;
la commande échoue s'ils diffèrent (ADR 0004).

## Capacités d'un fichier et de son volume

`--read-capability <fichier|dossier|owner/name>` rapporte, par fichier de poids ([lm.readcaps](../../src/core/ReadCaps.cppm)) :

| Champ | Contenu | Linux | Windows | macOS |
|---|---|---|---|---|
| `direct`, `refusal` | une lecture directe d'un bloc a été servie, sinon la raison | oui | oui | oui |
| `offsetAlignment`, `memoryAlignment` | ce que le système demande aux positions et longueurs, et aux adresses | `statx` (noyau 6.1) | secteur logique | rien n'est demandé |
| `filesystem` | le système de fichiers | oui | oui | oui |
| `device` | le périphérique bloc, ce d'où le volume est monté, ou le disque sous le volume | oui | oui | oui |
| `bus` | par où ce disque est relié (`nvme`, `sata`…) | non | oui | non |
| `raid` | le niveau d'un volume logiciel | oui | non | non |
| `rotational` | un disque qui tourne | oui | oui | non |

Sous Windows, `rotational` est la pénalité de positionnement que le pilote déclare (`IncursSeekPenalty`), comme dans le
rapport système : Windows ne dit pas la rotation elle-même.

Ce que le système ne dit pas est absent, jamais supposé. Un alignement demandé plus grand que les 4096 octets du moteur est
un refus. Puis, sur le plus gros fichier : la durée et le débit de lectures à des places tirées au hasard, pour 4 Kio,
64 Kio, 1 Mio et un expert, avec 1, 2, 4 et 8 lectures en vol (64 lectures par fil).

La commande joint aussi `hardware`, l'inventaire de [lm.hw](../../src/core/Hardware.cppm) : les accélérateurs, chacun une
fois quel que soit le nombre d'API qui le montrent, et les domaines mémoire dont ils allouent. `lockedMemoryLimit` est ce
que le processus peut verrouiller, et donc enregistrer auprès du système (`RLIMIT_MEMLOCK` sous Linux et macOS, `unlimited` quand il n'y a pas de limite ; sous Windows, la taille de travail
minimale du processus, qu'il peut relever lui-même : une borne haute seulement, signalée par `lockedMemoryLimitIsUpperBound`,
car `VirtualLock` en garde une part, non publiée, pour lui). Sous Windows, `workingSet`
donne aussi les tailles de travail minimale et maximale du processus.

La fiche des fichiers est jointe au résultat du banc. Le planificateur ne la lit pas : ses domaines mémoire et ses
accélérateurs viennent de l'inventaire de #196.

## Arène paginable ou verrouillée

`--arena-paging <fichier|dossier|owner/name> [--arena-mib n] [--pressure-mib n]` remplit une arène avec les premiers experts, une
fois paginable et une fois verrouillée (`mlock`, `VirtualLock`), écrit autant de mémoire qu'on le demande, puis chronomètre la
relecture de chaque expert de l'arène, avec la relecture d'un expert depuis le SSD pour repère. Une arène que le système
refuse de verrouiller (limite de mémoire verrouillée) le dit dans `unavailable`. Sous Windows, un refus à la taille de travail
par défaut est chronométré (`refusal` : experts verrouillés avant le refus, et temps jusqu'au retour à l'arène paginable),
puis la commande relève la taille de travail (`SetProcessWorkingSetSize`) et recommence (`raisedLimit`). Aucun modèle n'est chargé. Les résultats
sont dans le [bilan](lectures-bilan.md#arène-paginable-ou-verrouillée), l'[ADR 0062](../adr/0062-ne-pas-verrouiller-l-arene-des-experts.md) et l'[ADR 0064](../adr/0064-garder-l-arene-paginable-sous-windows.md).

## Ordonnancement

`--schedule-routes <enregistrement>` compte, sur les demandes d'une course, ce qu'auraient fait le regroupement des extents
voisins, la lecture par position et l'anticipation de la couche suivante, par l'usage (`usage`) ou par ce qui a suivi les
experts choisis (`follow`). Une prédiction n'utilise que ce que la course avait vu ; une lecture anticipée est `late` quand
moins de 0,7 ms séparent sa demande de son usage. Aucun modèle n'est chargé. `--read-benchmark --by-position` demande les
experts d'une rafale dans l'ordre des fichiers. Les résultats sont dans l'[ADR 0050](../adr/0050-lectures-a-la-demande.md).

## Donner la mémoire de l'hôte à la carte

`--host-import [Mio]` dit, pour chaque adaptateur Vulkan, s'il a `VK_EXT_external_memory_host` et quel alignement il exige,
vérifie qu'une région importée est copiée telle qu'elle est, compare le temps de copie à celui par tampon intermédiaire, et
donne le coût d'une soumission de 4 Kio avec et sans la région. Il mesure de même une région que le pilote alloue lui-même
(`allocated`), même sans l'extension. Aucun modèle n'est chargé. Les résultats sont dans
l'[ADR 0051](../adr/0051-ne-pas-importer-l-arene-dans-vulkan.md) et l'[ADR 0100](../adr/0100-prendre-l-arene-des-experts-dans-la-memoire-du-pilote.md).
