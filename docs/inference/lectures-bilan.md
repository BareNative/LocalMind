# Lectures des experts : références et pistes

[Architecture](README.md) · [Banc de lecture](lectures.md) · [ADR 0013](../adr/0013-lectures-directes-des-experts.md) ·
[ADR 0027](../adr/0027-garder-le-ssd-eveille.md)

Mesures du 21 décembre 2026 pour l'épique #174. Chacune vaut pour **la machine et le système qui l'ont donnée** : un poste
Linux, un MacBook Air ([macOS](#macos)) et, le 22 décembre, un poste Windows ([Windows](#windows)).

## Linux

### Machine

Ryzen 9 3900X, 92 Gio, Radeon AI PRO R9700 (RADV), Linux 7.0.0-48. « Disque seul » : NVMe PCIe 4.0 Lexar NM1090 PRO 4 To,
ext4, qui porte aussi le système, le swap et le modèle. « RAID 0 » : deux Lexar NM790 2 To, tranches de 512 Kio, XFS. Les
deux volumes diffèrent aussi par leur système de fichiers et leur occupation : leur comparaison ne sépare pas ces causes.
Environ 23 Gio de swap étaient occupés par d'autres programmes pendant les mesures.

### Génération et sonde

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

### Pauses et réveil du disque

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

### Pression mémoire

Les 964 lectures d'une course enregistrée, deux passes (la première après avoir vidé le cache de pages), sous
`systemd-run -p MemoryMax=1G -p MemorySwapMax=0` pour la contrainte. Attente en ms, p50 / p99, médiane de trois courses.

| Voie | Sans limite, 1re | Sans limite, 2e | 1 Gio, 1re | 1 Gio, 2e |
|---|---:|---:|---:|---:|
| `direct` | 0,72 / 5,8 | 0,70 / 5,3 | 0,70 / 5,3 | 0,70 / 4,8 |
| `buffered` | 3,3 / 8,9 | 0,37 / 2,0 | 3,3 / 9,1 | 2,1 / 9,1 |
| `mapped` | 6,1 / 17 | 0,32 / 2,4 | 4,9 / 16 | 6,2 / 14 |

Quand la mémoire contient les experts, le cache de pages divise l'attente par deux. Quand elle ne les contient pas, les
lectures directes sont trois à neuf fois plus courtes et ne varient pas. C'est le choix actuel du moteur.

### Lectures de 1,7 s

Sur le disque seul, 13 passes du banc sur 80 ont au moins une lecture de 1,63 à 1,76 s ; aucune sur 26 sur le RAID 0, moins
exposé. Elles arrivent avec `direct`, `buffered`, `mapped` et `uring`, avec et sans lectures d'entretien, et les lectures
en vol au même moment finissent ensemble : **le blocage vient du périphérique ou de dessous la voie de lecture**, pas du
moteur. La cause reste inconnue. La chercher demande les droits d'administrateur (journal d'erreurs et états d'énergie du
disque, trace `nvme`) : différé.

## macOS

### Machine

MacBook Air M2 (8 cœurs), 16 Go de mémoire unifiée, SSD interne (APFS), macOS (Darwin 27.2), MoltenVK 1.4.2, sur secteur,
capot ouvert, veille empêchée par `caffeinate`. 2 Go de swap occupés et des programmes ouverts pendant les mesures (charge
moyenne de 1,6 à 5,7). Des courses faites sur batterie avec la mémoire saturée (0,2 token/s) ont été écartées.

### Génération et sonde

Mistral 5 Nano, `--run`, `--effort low`, température 0, 200 tokens, prompt de 28 tokens, trois courses successives.

| | Sonde, séquentiel | Sonde, 8 lectures de la taille d'un expert | SSD pendant la génération |
|---|---:|---:|---:|
| Go/s | 3,07 | 3,43 | 3,15 à 3,24 |

Le débit en génération atteint **92 à 95 % de la sonde en parallèle**.

| Par course | 1 | 2 | 3 |
|---|---:|---:|---:|
| Tokens/s | 0,85 | 0,87 | 0,85 |
| Premier token, s | 33,6 | 34,4 | 33,8 |
| Entre deux tokens, p50 / p99, s | 1,18 / 1,23 | 1,16 / 1,23 | 1,18 / 1,20 |
| Lectures du SSD | 55 157 | 43 095 | 41 737 |
| Octets lus sur le SSD, Go (sur 212 d'experts) | 185 | 144 | 140 |
| Attente des lectures, s (sur 231 à 235) | 57 | 46 | 44 |
| Processeur, s | 434 | 446 | 406 |
| Mémoire résidente de pointe, Gio | 2,7 | 2,4 | 2,8 |
| Matrices sur la carte | 337 | 334 | 370 |

La part du tronc portée par la carte suit la mémoire libre au chargement. La mémoire résidente peut ne pas compter les
allocations du pilote Metal.

### Pauses

Voie `direct`, motif synthétique, sur les fichiers du modèle, médiane de trois répétitions. Temps de service d'une lecture,
sans lectures d'entretien : le moteur n'en fait pas sous macOS.

| Pause, ms | 0 | 5 | 10 | 20 | 30 | 50 | 100 | 1000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| p50, ms | 3,0 | 3,0 | 3,1 | 3,2 | 3,1 | 3,7 | 3,5 | 3,8 |
| p99, ms | 3,6 | 3,7 | 3,8 | 3,8 | 3,7 | 5,2 | 4,5 | 4,7 |

Après 50 ms et plus sans lecture, la médiane monte de 0,4 à 0,8 ms. Dans la première des trois courses enregistrées, 263
des 5 662 intervalles entre deux demandes à l'arène (4,6 %) atteignent 50 ms (médiane : 28 ms). Ces intervalles comprennent
la lecture précédente, donc le repos du disque est plus court encore : le réveil coûterait de l'ordre de 0,2 s sur 235.

### Voies de lecture

Attente d'une demande, p50 / p95 en ms, première passe (cache de pages vidé), médiane de trois répétitions. « Court » : 256
demandes synthétiques, 2,1 Go. « Enregistré » : les 600 premières des 5 663 demandes d'une course (la course entière,
198 Go par passe, aurait pris des heures), 8 342 experts dont 4 237 distincts, pauses d'origine. « Long » : 4 000 demandes
synthétiques, 34 Go lus dont 26 Go distincts, plus que la mémoire. « Chargé » : « court » avec 8 fils de calcul.

| Voie | Court | Enregistré | Long | Chargé |
|---|---:|---:|---:|---:|
| `direct` | 3,3 / 3,8 | 10,2 / 66 | 3,3 / 3,7 | 4,3 / 10,1 |
| `buffered` | 3,2 / 4,2 | 6,0 / 65 | 3,1 / 4,2 | non mesuré |
| `mapped` | 7,8 / 10,1 | 17,6 / 192 | 11,8 / 20,4 | non mesuré |
| `dispatch` | 4,2 / 4,9 | 10,1 / 77 | 4,0 / 5,1 | 5,1 / 10,3 |
| `rdadvise` | 3,4 / 4,1 | 5,8 / 70 | 3,2 / 4,2 | 3,6 / 10,9 |

| Rejeu enregistré, première passe | `direct` | `buffered` | `mapped` | `dispatch` | `rdadvise` |
|---|---:|---:|---:|---:|---:|
| Durée, pauses comprises, s | 38,1 | 36,2 | 49,5 | 38,9 | 35,8 |
| Processeur, s | 2,5 | 13,6 | 13,1 | 8,6 | 14,0 |

À travers le cache de pages (`buffered`, `rdadvise`), le rejeu attend deux fois moins en médiane parce qu'il redemande des
experts encore en mémoire ; il finit 6 % plus tôt et coûte plus de cinq fois le processeur. Les octets n'ont été comparés au
fichier que dans le motif court (tous égaux).

### Pression mémoire

macOS n'offre pas l'équivalent d'une limite de groupe de contrôle : la contrainte est ici le motif long, plus grand que la
mémoire. La seconde passe n'y gagne rien par le cache (`buffered` 72 s contre 71 à la première), et `direct` garde la même
attente (3,3 ms) pour un processeur trois fois moindre.

### Import de mémoire hôte

`--host-import [Mio]` sur l'Apple M2 (MoltenVK 1.4.2), médiane de trois courses. L'import est accepté, avec un alignement de
16 384 octets, et les octets relus sont ceux écrits après l'import dans chaque course.

| Région importée | Import (une fois) | Soumission de 4 Kio, sans / avec |
|---:|---:|---:|
| 16 Mio | 0,16 ms | 0,17 / 0,17 ms |
| 64 Mio | 0,53 ms | 0,19 / 0,19 ms |
| 256 Mio | 2,1 ms | 0,20 / 0,20 ms |
| 1 Gio | 8,6 ms | 0,20 / 0,20 ms |
| 4 Gio | 44 ms | 0,20 / 0,20 ms |

| Octets copiés | 3,5 Mo | 35 Mo | 64 Mio |
|---|---:|---:|---:|
| Par le tampon intermédiaire | 0,37 ms | 2,0 ms | 3,5 ms |
| Depuis la région importée | 0,31 ms | 1,1 ms | 1,8 ms |

Contrairement à RADV ([ADR 0051](../adr/0051-ne-pas-importer-l-arene-dans-vulkan.md)), la région importée n'alourdit pas les
soumissions. Le gain est de 0,06 ms pour un bloc de la taille d'un expert et ne grandit qu'avec de grandes copies, que le
moteur ne fait pas pour ses experts. Dans les courses ci-dessus, aucun expert n'est envoyé à la carte ; même si les quelque
64 000 experts d'une course l'étaient un par un, le gain serait d'environ 4 s sur 235, moins de 2 %. La décision de
l'ADR 0051 reste : le moteur garde le tampon intermédiaire. La revoir demanderait une arène alignée sur 16 Kio et un chemin
qui envoie des experts à la carte pendant la génération.

### Courses avec changements de sujet, prompt par morceaux et vérification spéculative

Trois courses enregistrées sur le même Mac (`--run --effort low`, température 0, `--record-routes`), chacune une seule fois.

| Course | Prompt | Jetons | Demandes à l'arène | Lectures du SSD | tokens/s | Premier token, s |
|---|---|---:|---:|---:|---:|---:|
| Trois sujets sans rapport, l'un après l'autre | 61 tokens | 120 | 3 683 | 38 901 | 0,42 | 81 |
| Texte de 327 tokens à lire, réponse d'une phrase | 327 tokens | 30 | 1 300 | 38 311 | 0,45 | 407 |
| Explication d'un SSD, drafter (`--mtp on --draft-tokens 2`) | 28 tokens | 100 | 2 850 | 25 443 | 0,60 | 32 |

Le drafter propose 65 tokens et en fait accepter 34. Sans `--mtp on`, `--draft-tokens` ne fait rien : un premier
enregistrement, sans brouillon (0 token proposé), a été écarté. Ces courses vont plus lentement (0,4 à 0,6 token/s) que celles de la section
« Génération et sonde » (0,85) ; la cause n'a pas été cherchée.

**Anticipation, regroupement, ordre** (`--schedule-routes`) : le regroupement des extents voisins supprime 4,5, 18,7 et 5,4 %
des demandes ; l'ordre par position change 243, 52 et 205 demandes. L'anticipation de la couche suivante par ce qui a suivi
les experts choisis, à profondeur 1, lit 3 267, 1 080 et 1 782 experts dont 64, 60 et 55 % servent, et évite 5,4, 1,7 et 3,9 %
des lectures ; à profondeur 8 elle en évite 28,5, 10,6 et 22,1 % en lisant plus d'experts qui ne servent pas (40 à 50 % servent). Aucune
lecture n'est tardive : à une seconde et demie par token, l'hôte a le temps. L'évitement est un majorant (il suppose que
l'anticipation ne ralentit pas les lectures demandées). Les chiffres de l'[ADR 0050](../adr/0050-lectures-a-la-demande.md)
(moins de 3 % de lectures vues, la moitié trop tard) viennent d'une autre machine, sous Linux : ils ne se
transposent pas à ce Mac.

**Rejeu dans le banc**, 600 premières demandes de chaque course (les courses entières lisent de 86 à 130 Go par passe),
pauses d'origine bornées à 100 ms, deux voies, deux passes :

| Course | Voie | Durée, s | Attente p50 / p95, ms | Processeur, s |
|---|---|---:|---:|---:|
| Sujets | `direct` | 51,7 | 11,3 / 24,0 | 4,0 |
| Sujets | `rdadvise` | 51,5 | 9,3 / 23,6 | 16,0 |
| Morceaux | `direct` | 92,5 | 37,5 / 151 | 6,9 |
| Morceaux | `rdadvise` | 94,2 | 32,9 / 169 | 47,0 |
| Drafter | `direct` | 53,6 | 13,0 / 20,9 | 3,9 |
| Drafter | `rdadvise` | 51,3 | 7,5 / 18,7 | 17,7 |

(première passe ; la seconde donne les mêmes chiffres à 2 % près.) Le prompt par morceaux lit 33 137 experts pour 600
demandes : ses rafales sont plus grandes, d'où la durée et l'attente. À travers le cache de pages, l'attente médiane baisse de
12 à 42 %, la durée de 0 à 4 %, et le processeur est multiplié par quatre à sept : la conclusion de l'[ADR 0061](../adr/0061-garder-les-lectures-directes-sous-macos.md)
tient pour les trois sortes de courses.

**Routes imposées en direct** : la course du drafter rejouée avec `--follow-routes` sur son propre enregistrement donne
0,63 token/s contre 0,60 et 24 818 lectures contre 25 443, une seule course chacune : cette différence n'est pas établie. Le
routeur aurait choisi la même liste d'experts dans 1 855 des 4 368 consultations, et le même ordre dans 1 115.

### Arène paginable ou verrouillée

`--arena-paging` remplit une arène de 1 Gio (321 experts) avec les premiers experts du modèle, la verrouille ou non (`mlock`),
puis, trois fois, écrit une page sur quatre d'une mémoire aléatoire de la taille de « pression » et relit chaque expert de
l'arène en le parcourant en entier. L'arène est laissée seule pendant ce temps, comme entre deux tours de conversation. Médiane
de trois courses, temps d'un expert en ms ; la relecture d'un expert depuis le SSD, cache vidé, prend 1,2 à 1,4 ms.

| Pression | Paginable, p50 | p95 | p99 | max | Verrouillée, p50 | p95 | p99 | max |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| avant (arène juste remplie) | 0,17 | 0,18 | 0,19 | 0,22 | 0,18 | 0,19 | 0,2 | 0,2 |
| 4 Gio | 0,17 | 0,18 | 0,2 | 0,24 | 0,17 | 0,18 | 0,2 | 0,21 |
| 8 Gio | 0,17 | 0,18 | 0,2 | 0,22 | 0,17 | 0,18 | 0,19 | 0,22 |
| 12 Gio | 13,3 | 34,5 | 54,9 | 79,5 | 0,17 | 0,18 | 0,19 | 0,58 |
| 16 Gio | 14,4 | 46,8 | 77,2 | 156 | 0,18 | 0,19 | 0,23 | 0,93 |

Tant que le système a de quoi les garder, les pages de l'arène restent en mémoire. Dès qu'il swappe (jusqu'à 11 Go de swap
occupés pendant ces courses), relire un expert paginable coûte **onze fois sa relecture depuis le SSD**, et jusqu'à cent
fois. L'arène verrouillée ne varie pas, et les octets sont ceux d'avant dans toutes les courses. Les deux arènes comptent le
même 1 Gio : verrouiller reprend à d'autres programmes la mémoire que le système leur aurait laissée. Ce banc ne mesure pas
l'effet de ce transfert sur eux.

## Windows

### Machine

i7-8700 (6 cœurs, 12 fils), 16 Go de RAM, RTX 4060 Ti 16 Go (pilote 617.42), NVMe PCIe 3.0 Crucial P1 1 To en NTFS, qui
porte aussi le système, le fichier d'échange (géré par le système) et le modèle ; Windows 11 (10.0.22631), MSVC 19.52.
Poste sur secteur, veille empêchée pendant les campagnes, antivirus du système actif, sans exclusion du dossier du modèle
(la créer demande les droits d'administrateur, que les mesures n'ont pas).
Mémoire libre avant les courses : 9,4 à 13,4 Gio ; fichier d'échange occupé : 0,7 à 3,2 Go. La campagne des voies, arrêtée
une fois par manque de mémoire pendant le motif long en `mapped`, a repris à la course interrompue.
Ces mesures précèdent la fusion dans la pile des changements de `develop` sur le suivi des soumissions Vulkan (#261 à #272) :
les courses de génération n'ont pas été refaites après.

### Première passe et cache de pages

Windows n'a pas de demande qui dise « oublie ce fichier ». Ouvrir le fichier sans tampon (`FILE_FLAG_NO_BUFFERING`) puis le
fermer retire du cache les pages qu'il en gardait : c'est ce que fait `io::dropCached` sur ce système. Vérifié par le temps
de relecture des 2 premiers Gio d'un fragment du modèle, une fois par mode :

| Lecture | Première | Deuxième | Après l'ouverture sans tampon | Ensuite |
|---|---:|---:|---:|---:|
| à travers le cache, s | 1,50 | 0,39 | 1,42 | 0,36 |
| par une projection des fichiers, s | 2,62 | 0,75 | 2,71 | 0,75 |

Après l'ouverture, la relecture revient au temps du disque dans les deux cas. La documentation du système ne garantit pas ce
comportement, et les pages qu'un processus projette encore peuvent rester : « première passe » veut dire ici « après cette
demande », comme sous Linux et macOS.

### Ce que le système dit

`--read-capability` sur le modèle : lectures directes acceptées, alignement demandé de 512 octets (secteur logique), NTFS,
`PhysicalDrive0`, bus `nvme`, disque sans rotation. La taille de travail du processus est de 200 Kio au minimum et 1 380 Kio au
maximum ; le minimum est annoncé comme borne haute de ce que `VirtualLock` accepte (`lockedMemoryLimit`,
`lockedMemoryLimitIsUpperBound`) : un processus neuf, sur ce poste, a verrouillé 168 Kio page à page avant le refus (erreur
1453), trois fois sur trois. C'est loin d'une arène de 1 Gio : la verrouiller demande de relever le working set.

### Génération et sonde

Mistral 5 Nano, `--run`, `--effort low`, température 0, 200 tokens, prompt de 36 tokens, trois courses successives, taille
de l'arène laissée au placement : elle suit la mémoire libre au chargement. La sonde est `--bench`, trois fois.

| | Sonde, séquentiel | Sonde, 8 lectures de la taille d'un expert | SSD pendant la génération |
|---|---:|---:|---:|
| Go/s | 1,76 | 1,59 | 1,25 à 1,33 |

Le débit en génération (octets lus sur le temps avec au moins une lecture en vol) atteint **79 à 84 % de la sonde en
parallèle**.

| Par course | 1 | 2 | 3 |
|---|---:|---:|---:|
| Tokens/s | 3,12 | 3,19 | 3,48 |
| Premier token, s | 9,9 | 9,4 | 8,8 |
| Entre deux tokens, p50 / p99, s | 0,32 / 0,44 | 0,32 / 0,49 | 0,29 / 0,46 |
| Arène, experts | 1 904 | 2 161 | 2 896 |
| Lectures du SSD | 10 727 | 9 613 | 7 244 |
| Octets lus sur le SSD, Go (sur 220 d'experts) | 35,9 | 32,2 | 24,2 |
| Temps avec au moins une lecture en vol, s | 27,1 | 25,1 | 19,4 |
| Processeur, s | 5,9 | 5,6 | 5,9 |
| Mémoire résidente de pointe, Gio | 10,0 | 11,7 | 11,3 |
| Chargement (`loadSeconds`), s | 59 | 59 | 67 |

La carte porte 429 matrices, des tokens entiers et un cache de 2 165 experts.

**Vérification du rapport.** Une quatrième course a été observée de l'extérieur, le processus relevé toutes les 100 ms :

| Sur la génération (65 s) | Rapport de la course | Relevé extérieur |
|---|---:|---:|
| Processeur, s | 6,0 | 6,8 |
| Mémoire résidente de pointe, Go | 13,22 | 13,21 |
| Mémoire privée de pointe, Go | non rapportée | 26,9 |

`loadSeconds` valait 76 s pour 78 s entre le lancement et le début de la génération, et `firstTokenSeconds` suit
`promptSeconds`. Le relevé extérieur du processeur inclut la fin du processus. `peakRamBytes` est l'ensemble de travail : la
mémoire privée engagée, qui en atteint ici le double, n'y est pas.

### Pauses

Voie `direct`, motif synthétique (256 demandes de deux ou trois experts), sur les fichiers du modèle, médiane de trois
répétitions entremêlées, première passe. Temps de service d'une lecture, sans lectures d'entretien : le moteur n'en fait pas
sous Windows.

| Pause, ms | 0 | 5 | 10 | 20 | 30 | 50 | 100 | 1000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| p50, ms | 6,3 | 7,8 | 7,1 | 7,0 | 7,4 | 7,3 | 7,8 | 7,7 |
| p99, ms | 10,6 | 12,2 | 11,6 | 11,6 | 11,6 | 12,0 | 12,1 | 12,3 |

Après une pause, la médiane monte de 0,7 à 1,5 ms par rapport à des rafales collées, sans croître avec la durée de la pause.

Le banc ne prenait pas les pauses demandées sous ce système : une attente de 1 ms en durait environ 8, au rythme de
l'horloge de Windows. Il dort désormais sur un minuteur de haute résolution et rapporte `restMs`, la pause réellement prise
(5,3 ms pour 5 demandées, 10,3 pour 10).

Les lectures d'entretien de l'[ADR 0027](../adr/0027-garder-le-ssd-eveille.md) ont été essayées sous Windows, par une
modification non conservée qui les active avec le même minuteur (une variable de condition n'y tient pas une période de
2 ms). Attente médiane d'une demande, en ms, trois répétitions alternées :

| Pause | 5 ms | 10 ms | 30 ms | 100 ms |
|---|---:|---:|---:|---:|
| Avec lectures d'entretien | 7,9 | 8,2 | 8,4 | 8,5 |
| Sans | 8,1 | 7,8 | 8,2 | 8,3 |

Elles ne reprennent rien et ne sont pas adoptées. La cause du surcoût après une pause n'a pas été cherchée.

Dans une course enregistrée de 200 tokens, 67 des 5 400 intervalles entre deux demandes à l'arène (1,2 %) atteignent 50 ms
(médiane : 9 ms). Ces intervalles comprennent la lecture précédente.

### Voies de lecture

Attente d'une demande, p50 / p95 en ms, première passe (cache de pages vidé), médiane de trois répétitions, pool de huit
fils pour `direct`. « Court » : 256 demandes synthétiques, 2,1 Go. « Enregistré » : les 600 premières demandes à l'arène
d'une course de 200 tokens, dont 282 lisent (1 822 experts, 1 720 distincts), pauses d'origine. « Long » : 4 000 demandes
synthétiques, 33,5 Go lus, plus que la mémoire. « Chargé » : « court » avec 12 fils de calcul. `ioring` a été mesurée dans
une seconde campagne, alternée avec `iocp`, qui y redonne ses chiffres à 0,1 ms près en médiane et en p95.

| Voie | Court | Enregistré | Long | Chargé |
|---|---:|---:|---:|---:|
| `direct` | 7,6 / 10,8 | 6,1 / 100 | 7,8 / 11,0 | 7,5 / 9,8 |
| `buffered` | 8,6 / 12,9 | 5,7 / 100 | 7,4 / 11,5 | 8,0 / 10,6 |
| `mapped` | 27,7 / 41,8 | 16,8 / 360 | 14,6 / 39,6 | 21,4 / 35,5 |
| `iocp` | 6,5 / 7,7 | 4,6 / 100 | 6,5 / 7,6 | 6,4 / 7,4 |
| `ioring` | 6,5 / 7,8 | 4,6 / 101 | 6,5 / 7,6 | 6,5 / 7,4 |

| Première passe | `direct` | `buffered` | `mapped` | `iocp` | `ioring` |
|---|---:|---:|---:|---:|---:|
| Rejeu enregistré, pauses comprises, s | 12,0 | 11,7 | 22,6 | 11,5 | 11,5 |
| Motif long, s | 73 | 71 | 122 | 66 | 65 |
| Motif long, processeur, s | 0,3 | 2,5 | 7,3 | 0,8 | 0,6 |

À la seconde passe, `direct`, `iocp` et `ioring` redonnent les mêmes chiffres. À travers le cache (`buffered`, `mapped`),
quand les experts relus tiennent en mémoire, la médiane tombe à 1,1 à 1,9 ms ; sur le motif long, elle reste à 6,7 ms pour
`buffered` et 14,5 ms pour `mapped`. Les octets ont été comparés au fichier dans le motif court (tous égaux).

**De bout en bout.** Une modification non conservée a branché `iocp` sur le moteur. Cinq paires de courses de 200 tokens,
dans l'ordre pool puis `iocp`, `iocp` puis pool, et ainsi de suite, avec une arène de 6 Gio et les routes d'une même course
imposées (`--follow-routes`) :

| Médiane de cinq courses | Pool | `iocp` |
|---|---:|---:|
| Tokens/s | 4,97 | 4,91 |
| Temps avec au moins une lecture en vol, s | 22,2 | 22,9 |
| Entre deux tokens, p50, s | 0,20 | 0,20 |
| Processeur, s | 3,3 | 4,1 |

Le rapport des débits d'une paire va de 0,98 à 1,01 : le gain du banc ne se retrouve pas. Le moteur garde le pool
([ADR 0063](../adr/0063-garder-les-lectures-directes-sous-windows.md)). Ces courses à routes imposées vont plus vite que les
courses libres ci-dessus ; la cause n'a pas été cherchée.

### Import de mémoire hôte

`--host-import [Mio]` sur la RTX 4060 Ti (pilote 617.42), médiane de trois courses. L'import est accepté, avec un alignement
de 4 096 octets, et les octets relus sont ceux écrits après l'import dans chaque course.

| Région importée | Import (une fois) | Soumission de 4 Kio, sans / avec | 3,5 Mo par le tampon / depuis la région |
|---:|---:|---:|---:|
| 16 Mio | 0,19 ms | 0,06 / 0,05 ms | 1,0 / 0,77 ms |
| 64 Mio | 0,54 ms | 0,06 / 0,05 ms | 1,0 / 0,68 ms |
| 256 Mio | 1,9 ms | 0,07 / 0,07 ms | 2,1 / 1,3 ms |
| 1 Gio | 7,8 ms | 0,08 / 0,07 ms | 2,7 / 2,4 ms |
| 4 Gio | 37 ms | 0,06 / 0,06 ms | 3,2 / 2,7 ms |

| Depuis une région de 1 Gio | 3,5 Mo | 35 Mo | 64 Mio |
|---|---:|---:|---:|
| Par le tampon intermédiaire | 2,7 ms | 8,7 ms | 15,9 ms |
| Depuis la région importée | 2,4 ms | 5,7 ms | 10,6 ms |

Comme sous MoltenVK et contrairement à RADV ([ADR 0051](../adr/0051-ne-pas-importer-l-arene-dans-vulkan.md)), la région
importée n'alourdit pas les soumissions. Pour un bloc de la taille d'un expert, le gain va de 0,25 à 0,75 ms selon la taille
de la région ; une course de 200 tokens envoie environ 1 100 experts à la carte, soit moins d'une seconde sur les 65 de la
génération. La décision de l'ADR 0051 reste. La revoir demanderait un moteur qui envoie bien plus d'experts à la carte
pendant la génération.

### Arène paginable ou verrouillée

`--arena-paging`, arène de 1 Gio (321 experts), pression de 25 à 100 % de la mémoire libre au début de la campagne
(11,5 Gio), médiane de trois courses, temps de relecture d'un expert en ms. La relecture d'un expert depuis le SSD, cache
vidé, prend 2,5 à 2,9 ms.

| Pression | Paginable, p50 | p95 | p99 | max | Verrouillée, p50 | p95 | p99 | max |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| avant (arène juste remplie) | 0,26 | | 0,31 à 0,39 | 0,36 à 0,42 | 0,26 | | 0,32 à 1,19 | 0,37 à 1,9 |
| 2,9 Gio (25 %) | 0,26 | 0,41 | 0,47 | 0,58 | 0,26 | 0,38 | 0,44 | 0,50 |
| 5,7 Gio (50 %) | 0,31 | 0,46 | 0,54 | 0,66 | 0,26 | 0,35 | 0,44 | 0,67 |
| 8,6 Gio (75 %) | 0,26 | 0,41 | 0,46 | 0,60 | 0,26 | 0,34 | 0,45 | 0,50 |
| 11,5 Gio (100 %) | 1,17 | 3,7 | 24 | 418 | 0,26 | 0,30 | 0,36 | 0,66 |

À 100 %, les trois courses diffèrent beaucoup : médiane de 0,40 à 2,57 ms, p99 de 0,50 à 94 ms, maximum de 0,6 ms à 1 s.
Le fichier d'échange monte alors à 2,0 à 3,6 Go (1,2 à 2,2 Go au repos). La pression de 125 % n'est **pas mesurée** : la
seule course n'avait pas fini après environ neuf minutes et a été arrêtée, le poste étant à court de mémoire. Les octets
sont ceux d'avant dans toutes les courses.

**Verrouiller sous Windows.** À la taille de travail par défaut (200 Kio au minimum), `VirtualLock` refuse dès le premier
expert, en 0,02 à 0,5 ms : le repli sur l'arène paginable ne coûte rien et la laisse telle qu'elle est. Après
`SetProcessWorkingSetSize`, qui n'a pas demandé de droits d'administrateur, l'arène de 1 Gio se verrouille entière dans les
douze courses. Relever la taille de travail minimale promet au processus cette mémoire contre les autres programmes ; l'effet
sur eux n'est pas mesuré ([ADR 0064](../adr/0064-garder-l-arene-paginable-sous-windows.md)).

### Courses avec changements de sujet, prompt par morceaux et vérification spéculative

Trois courses enregistrées (`--run --effort low`, température 0, `--record-routes`), chacune une seule fois.

| Course | Prompt, tokens | Tokens générés | Demandes à l'arène | Lectures du SSD | tokens/s | Premier token, s |
|---|---:|---:|---:|---:|---:|---:|
| Trois sujets sans rapport | 60 | 120 | 3 615 | 6 887 | 3,29 | 14 |
| Texte à lire par morceaux de 32 (`--prompt-chunk 32`) | 320 | 30 | 2 542 | 10 798 | 3,55 | 61 |
| Explication d'un SSD, drafter (`--mtp on --draft-tokens 2`) | 36 | 100 | 2 464 | 4 113 | 3,52 | 8 |

Le drafter propose 63 tokens et en fait accepter 36.

**Anticipation, regroupement, ordre** (`--schedule-routes`) : le regroupement des extents voisins supprime 3,6, 7,3 et 2,6 %
des demandes ; l'ordre par position change 1 401, 370 et 1 021 demandes. L'anticipation de la couche suivante par ce qui a
suivi les experts choisis, à profondeur 1, lit 3 267, 1 053 et 1 753 experts dont 8, 21 et 8 % servent, et évite 3,7, 2,0 et
3,3 % des lectures ; à profondeur 8 elle en évite 12,5, 10,5 et 9,6 %, avec 3 à 14 % d'experts qui servent. Par l'usage, la
course du prompt par morceaux va plus loin (7,3 % à profondeur 1, 42 % à profondeur 8, 25 à 35 % d'experts qui servent) ; les
deux autres restent sous 11 %. Au plus 15 lectures anticipées arriveraient trop tard. L'évitement est un majorant.

**Rejeu dans le banc**, 600 premières demandes à l'arène de chaque course (188, 72 et 261 d'entre elles lisent : 9,3, 12,3 et
5,9 Go), pauses d'origine bornées à 100 ms, première passe, médiane de trois répétitions :

| Course | Voie | Durée, s | Attente p50 / p95, ms | Processeur, s |
|---|---|---:|---:|---:|
| Sujets | `direct` | 14,2 | 7,2 / 139 | 0,0 |
| Sujets | `buffered` | 13,7 | 7,0 / 117 | 0,5 |
| Sujets | `iocp` | 13,9 | 4,9 / 136 | 0,1 |
| Morceaux | `direct` | 15,5 | 103 / 180 | 0,0 |
| Morceaux | `buffered` | 13,9 | 90 / 152 | 0,5 |
| Morceaux | `iocp` | 15,2 | 104 / 184 | 0,2 |
| Drafter | `direct` | 12,1 | 7,1 / 92 | 0,0 |
| Drafter | `buffered` | 12,2 | 7,3 / 93 | 0,4 |
| Drafter | `iocp` | 11,7 | 5,1 / 96 | 0,0 |

À la seconde passe, `buffered` retombe à 1,2 ms en médiane sur les sujets et le drafter, 20 ms sur les morceaux, et finit en
8,5 à 9,0 s ; les deux autres voies redonnent leurs chiffres. Les rafales du prompt par morceaux sont plus grandes (en
moyenne 51 experts par demande qui lit), et `iocp` n'y gagne rien sur le pool : cela ne change pas
l'[ADR 0063](../adr/0063-garder-les-lectures-directes-sous-windows.md).

**Routes imposées en direct** : la course du drafter rejouée avec `--follow-routes` sur son propre enregistrement donne
2,4 tokens/s contre 3,5, avec 4 201 lectures contre 4 113 et 29 tokens acceptés contre 36, une seule course chacune : la
cause de l'écart n'a pas été cherchée. Le routeur aurait choisi la même liste d'experts dans 1 257 des 4 956 consultations,
et le même ordre dans 1 137 ; 28 consultations portent sur des positions que l'enregistrement n'a pas.

## Statut de chaque piste

*Adoptée* : dans le moteur ou le banc. *Écartée* : mesurée ici, sans gain. *Différée* : non mesurée, avec ce qui manque.
Une voie non adoptée n'est pas activée dans le moteur.

### Mesure et contrat

| Piste | Statut | Preuve ou condition |
|---|---|---|
| Banc qui rejoue les lectures du moteur | adoptée | `--read-benchmark` ; mesuré sous Linux et [macOS](#macos) ; Windows : mesuré ([Windows](#windows)) |
| Capacités par fichier et volume | adoptée en partie | `--read-capability` ; domaines mémoire, adaptateurs et limites d'enregistrement non décrits, et le planificateur ne les lit pas |
| Voie soumission/complétion, durées de vie, appareils simulés | adoptée | [ADR 0048](../adr/0048-voie-de-lecture-separee-de-l-arene.md) |
| Identité du checkpoint, priorité et échéance dans une demande | différée | le contrat d'exécution de l'ADR 0037 |
| Regroupement, ordre par position, anticipation | écartée | [ADR 0050](../adr/0050-lectures-a-la-demande.md) |
| Ordre par échéance | sans objet | le moteur attend une demande avant la suivante |
| Changements de sujet, vérification spéculative, rejeu à routes fixes en direct | mesurés sous macOS et Windows | [courses sous macOS](#courses-avec-changements-de-sujet-prompt-par-morceaux-et-vérification-spéculative), [sous Windows](#courses-avec-changements-de-sujet-prompt-par-morceaux-et-vérification-spéculative-1) ; Linux : une course de chaque sorte à enregistrer |
| Alignements de décalage, longueur et adresse | mesurés | `--read-capability` ; la fenêtre de 4096 octets suffit sur ce volume |
| Arène paginable ou verrouillée | mesurée, non adoptée | [ADR 0062](../adr/0062-ne-pas-verrouiller-l-arene-des-experts.md) (macOS), [ADR 0064](../adr/0064-garder-l-arene-paginable-sous-windows.md) (Windows, 125 % de la mémoire libre non mesuré) |
| Arène partagée, NUMA, double tampon, formats compacts | différée | une machine à plusieurs nœuds pour NUMA ; des variantes d'arène à comparer |
| Disque seul contre volume en bandes | mesuré | ci-dessus |
| Disques indépendants, contention du swap et d'autres lecteurs | différée | des fragments répartis sur deux disques ; un disque sans swap |

### Voies par système

| Piste | Statut | Preuve ou condition |
|---|---|---|
| `io_uring`, fichiers enregistrés, scrutation par le noyau | écartée | [ADR 0049](../adr/0049-io-uring-mesure-et-ecarte.md) |
| `io_uring`, tampons enregistrés | différée | une limite de mémoire verrouillée au-dessus de 8 Mio |
| `io_uring`, `IOPOLL` | non prise en charge ici | `nvme.poll_queues=0` |
| Ports de complétion (Windows) | écartés | [ADR 0063](../adr/0063-garder-les-lectures-directes-sous-windows.md) ; la voie `iocp` reste dans le banc |
| `IoRing` (Windows 11) | écartée | [ADR 0063](../adr/0063-garder-les-lectures-directes-sous-windows.md) ; la voie `ioring` reste dans le banc |
| `dispatch_io`, `F_RDADVISE` (macOS) | écartée | [ADR 0061](../adr/0061-garder-les-lectures-directes-sous-macos.md) ; les voies restent dans le banc |
| DirectStorage, Metal IO, MLX | différée | un moteur D3D12 ou Metal qui consomme le résultat ; la dépendance se discute d'abord |
| Coût des pauses sous macOS | mesuré ; entretien écarté | [ADR 0061](../adr/0061-garder-les-lectures-directes-sous-macos.md) |
| Coût des pauses sous Windows | mesuré ; entretien écarté | [ADR 0063](../adr/0063-garder-les-lectures-directes-sous-windows.md), [pauses](#pauses-1) |

### Chemins vers la carte et plusieurs cartes

| Piste | Statut | Preuve ou condition |
|---|---|---|
| Import de l'arène dans Vulkan | écartée sur RADV, MoltenVK et le pilote NVIDIA sous Windows | [ADR 0051](../adr/0051-ne-pas-importer-l-arene-dans-vulkan.md), [import sous macOS](#import-de-mémoire-hôte), [sous Windows](#import-de-mémoire-hôte-1) ; autres pilotes non mesurés |
| cuFile (GPUDirect Storage) | différée | une carte NVIDIA sous Linux natif ; ce que le moteur CUDA offre est dans [cuda.md](cuda.md) |
| hipFile | différée | un moteur HIP ; disque et système de fichiers pris en charge |
| SYCL, USM | différée | un moteur SYCL |
| Compteurs prouvant le chemin réellement emprunté | différée | un premier transfert direct à vérifier |
| Liens disque vers carte et entre cartes, diffusion, copie entre pairs, relais, répliques | différée | une seconde carte ; les liens hôte-carte sont mesurés par `--bench` ([ADR 0047](../adr/0047-liens-orientes.md)) |

### Énergie

| Piste | Statut | Preuve ou condition |
|---|---|---|
| Coût des lectures d'entretien en watts, température et énergie par token | différée | une mesure de puissance du disque ; jusqu'à 500 lectures de 4 Kio par seconde pendant la génération |
