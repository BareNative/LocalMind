# Lectures des experts : références et pistes

[Architecture](README.md) · [Banc de lecture](lectures.md) · [ADR 0013](../adr/0013-lectures-directes-des-experts.md) ·
[ADR 0027](../adr/0027-garder-le-ssd-eveille.md)

Mesures du 21 décembre 2026 pour l'épique #174. Elles valent pour **une machine et un système** ; Windows et macOS ne sont
pas mesurés.

## Machine

Ryzen 9 3900X, 92 Gio, Radeon AI PRO R9700 (RADV), Linux 7.0.0-48. « Disque seul » : NVMe PCIe 4.0 Lexar NM1090 PRO 4 To,
ext4, qui porte aussi le système, le swap et le modèle. « RAID 0 » : deux Lexar NM790 2 To, tranches de 512 Kio, XFS. Les
deux volumes diffèrent aussi par leur système de fichiers et leur occupation : leur comparaison ne sépare pas ces causes.
Environ 23 Gio de swap étaient occupés par d'autres programmes pendant les mesures.

## Génération et sonde (Linux)

Mistral 5 Nano sur le disque seul, `--run --expert-ram 8`, `--effort low`, température 0, 200 tokens, trois courses
successives. La sonde est `--bench`.

| | Sonde, séquentiel | Sonde, 8 lectures de la taille d'un expert | SSD pendant la génération |
|---|---:|---:|---:|
| Go/s | 4,9 | 6,5 | 4,9 à 5,0 |

Le débit en génération est de **76 à 78 % de la sonde en parallèle**, avec une file de deux ou trois lectures.

| Par course | 1 | 2 | 3 |
|---|---:|---:|---:|
| Tokens/s | 11,0 | 11,2 | 11,2 |
| Traitement du prompt (29 tokens), s | 1,97 | 1,94 | 1,83 |
| Lectures du SSD | 1270 | 1186 | 1132 |
| Octets lus sur le SSD, Go | 4,25 | 3,97 | 3,79 |
| Attente des lectures, s (sur 17,8 à 18,1) | 0,84 | 0,79 | 0,77 |
| Experts servis par la carte, Go (sur 213) | 199 | 200 | 200 |
| Experts servis par l'arène, Go | 13,8 | 13,0 | 13,0 |

`--run` ne rapporte ni les centiles de la latence entre tokens, ni le processeur, ni la mémoire de pointe : ils manquent à
ce bilan.

## Pauses et réveil du disque

Voie `direct`, motif synthétique (2 ou 3 experts de 3,3 Mo puis une pause), fichier aléatoire de 16 Gio. Attente médiane
d'une demande, en ms, avec et sans les lectures d'entretien. Trois répétitions à 10, 100 et 1000 ms (médiane), une aux
autres pauses.

| Pause | Disque seul, avec | Disque seul, sans | RAID 0, avec | RAID 0, sans |
|---:|---:|---:|---:|---:|
| 5 ms | 1,66 | 1,68 (p95 4,4) | 1,07 | 1,01 |
| 10 ms | 1,66 | 4,5 | 1,01 | 0,97 |
| 20 ms | 1,65 | 5,5 | 1,02 | 1,12 |
| 30 ms | 1,67 | 5,5 | 1,03 | 1,14 |
| 50 ms | 1,68 | 5,6 | 1,03 | 1,14 |
| 100 ms | 1,68 | 4,9 | 0,99 | 3,1 |
| 1000 ms | 16,4 | 16,4 | 3,4 | 3,4 |

- Le disque seul s'endort après quelques millisecondes ; les lectures d'entretien l'en empêchent (ADR 0027).
- Le RAID 0 paie aussi un réveil, mais seulement après une pause comprise entre 50 et 100 ms. Le banc de l'ADR 0027
  s'arrêtait à 30 ms : il ne pouvait pas le voir. Que les pauses de la génération sur ce volume l'aient atteint, ce qui
  expliquerait la lenteur d'avant #173, n'est pas montré.
- Après 1 s, hors de la fenêtre d'entretien (500 ms), le disque seul met 16 ms à répondre : la première lecture d'un tour
  de conversation le paie.

## Pression mémoire

Les 964 lectures d'une course enregistrée, deux passes (la première après avoir vidé le cache de pages), sous
`systemd-run -p MemoryMax=1G -p MemorySwapMax=0` pour la contrainte. Attente en ms, p50 / p99, médiane de trois courses.

| Voie | Sans limite, 1re | Sans limite, 2e | 1 Gio, 1re | 1 Gio, 2e |
|---|---:|---:|---:|---:|
| `direct` | 0,72 / 5,8 | 0,70 / 5,3 | 0,70 / 5,3 | 0,70 / 4,8 |
| `buffered` | 3,3 / 8,9 | 0,37 / 2,0 | 3,3 / 9,1 | 2,1 / 9,1 |
| `mapped` | 6,1 / 17 | 0,32 / 2,4 | 4,9 / 16 | 6,2 / 14 |

Quand la mémoire contient les experts, le cache de pages divise l'attente par deux. Quand elle ne les contient pas, les
lectures directes sont trois à neuf fois plus courtes et ne varient pas. C'est le choix actuel du moteur.

## Lectures de 1,7 s

Sur le disque seul, 13 passes du banc sur 80 ont au moins une lecture de 1,63 à 1,76 s ; aucune sur 26 sur le RAID 0, moins
exposé. Elles arrivent avec `direct`, `buffered`, `mapped` et `uring`, avec et sans lectures d'entretien, et les lectures
en vol au même moment finissent ensemble : **le blocage vient du périphérique ou de dessous la voie de lecture**, pas du
moteur. La cause reste inconnue. La chercher demande les droits d'administrateur (journal d'erreurs et états d'énergie du
disque, trace `nvme`) : différé.

## Statut de chaque piste

*Adoptée* : dans le moteur ou le banc. *Écartée* : mesurée ici, sans gain. *Différée* : non mesurée, avec ce qui manque.
Une voie non adoptée n'est pas activée dans le moteur.

### Mesure et contrat

| Piste | Statut | Preuve ou condition |
|---|---|---|
| Banc qui rejoue les lectures du moteur | adoptée | `--read-benchmark` ; Windows et macOS : essayé par la CI, pas mesuré |
| Capacités par fichier et volume | adoptée en partie | `--read-capability` ; domaines mémoire, adaptateurs et limites d'enregistrement non décrits, et le planificateur ne les lit pas |
| Voie soumission/complétion, durées de vie, appareils simulés | adoptée | [ADR 0048](../adr/0048-voie-de-lecture-separee-de-l-arene.md) |
| Identité du checkpoint, priorité et échéance dans une demande | différée | le contrat d'exécution de l'ADR 0037 |
| Regroupement, ordre par position, anticipation | écartée | [ADR 0050](../adr/0050-lectures-a-la-demande.md) |
| Ordre par échéance | sans objet | le moteur attend une demande avant la suivante |
| Changements de sujet, vérification spéculative, rejeu à routes fixes en direct | différée | des courses enregistrées qui les contiennent |
| Alignements de décalage, longueur et adresse | mesurés | `--read-capability` ; la fenêtre de 4096 octets suffit sur ce volume |
| Arène paginable, verrouillée ou partagée, NUMA, double tampon, formats compacts | différée | une machine à plusieurs nœuds pour NUMA ; des variantes d'arène à comparer |
| Disque seul contre volume en bandes | mesuré | ci-dessus |
| Disques indépendants, contention du swap et d'autres lecteurs | différée | des fragments répartis sur deux disques ; un disque sans swap |

### Voies par système

| Piste | Statut | Preuve ou condition |
|---|---|---|
| `io_uring`, fichiers enregistrés, scrutation par le noyau | écartée | [ADR 0049](../adr/0049-io-uring-mesure-et-ecarte.md) |
| `io_uring`, tampons enregistrés | différée | une limite de mémoire verrouillée au-dessus de 8 Mio |
| `io_uring`, `IOPOLL` | non prise en charge ici | `nvme.poll_queues=0` |
| Ports de complétion (Windows) | différée | une machine Windows ; la voie `iocp` est dans le banc |
| `IoRing` (Windows 11) | différée | les mêmes mesures d'`iocp` d'abord |
| `dispatch_io`, `F_RDADVISE` (macOS) | différée | une machine macOS ; les voies sont dans le banc |
| DirectStorage, Metal IO, MLX | différée | un moteur D3D12 ou Metal qui consomme le résultat ; la dépendance se discute d'abord |
| Coût des pauses sous Windows et macOS | différée | ces machines ; `--no-keep-awake` et `--gap-ms` le mesurent |

### Chemins vers la carte et plusieurs cartes

| Piste | Statut | Preuve ou condition |
|---|---|---|
| Import de l'arène dans Vulkan | écartée sur RADV | [ADR 0051](../adr/0051-ne-pas-importer-l-arene-dans-vulkan.md) ; autres pilotes non mesurés |
| cuFile (GPUDirect Storage) | différée | une carte NVIDIA et un moteur CUDA |
| hipFile | différée | un moteur HIP ; disque et système de fichiers pris en charge |
| SYCL, USM | différée | un moteur SYCL |
| Compteurs prouvant le chemin réellement emprunté | différée | un premier transfert direct à vérifier |
| Liens disque vers carte et entre cartes, diffusion, copie entre pairs, relais, répliques | différée | une seconde carte ; les liens hôte-carte sont mesurés par `--bench` ([ADR 0047](../adr/0047-liens-orientes.md)) |

### Énergie

| Piste | Statut | Preuve ou condition |
|---|---|---|
| Coût des lectures d'entretien en watts, température et énergie par token | différée | une mesure de puissance du disque ; jusqu'à 500 lectures de 4 Kio par seconde pendant la génération |
