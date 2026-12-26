# 0100. Prendre l'arène des experts dans la mémoire du pilote, quand une arène est demandée

- **Statut** : proposée
- **Date** : 2026-12-27
- **Tickets et PR liés** : #404, #403 ; complète l'[ADR 0051](0051-ne-pas-importer-l-arene-dans-vulkan.md)

## Contexte

L'ADR 0051 a écarté l'import de l'arène dans Vulkan : chaque soumission paie la région importée, lue ou non. La mémoire de l'hôte que le
pilote alloue lui-même n'avait pas été essayée.

`--host-import` la mesure maintenant à côté des deux autres voies. Radeon AI PRO R9700, RADV, Mesa 26.2.4 :

| Région tenue | Soumission de 4 Kio, allouée | Soumission de 4 Kio, importée | Un expert par le tampon | Un expert depuis la région allouée |
|---:|---:|---:|---:|---:|
| 256 Mio | 0,15 ms | 3,3 ms | 0,55 ms | 0,25 ms |
| 4 Gio | 0,15 ms | 65 ms | 0,60 ms | 0,25 ms |
| 8 Gio | 0,15 ms | 109 ms | 0,57 ms | 0,25 ms |

Sans région, la même soumission prend 0,15 ms.

## Décision

- **`Device::hostBlocks()`** donne des blocs de mémoire de l'hôte alloués par le pilote, visible, cohérente et en cache, par tampons d'un
  Gio au plus. `storeExperts()` copie directement un expert qui s'y trouve d'un seul tenant, sans passer par le tampon de transfert.
- **L'arène des experts y est prise quand une arène est demandée** et que la carte ne tient pas tous les experts. Sinon, elle est dans la
  mémoire du processus, comme avant : HIP, CUDA, Metal et Direct3D 12 ne changent pas.
- **Cette mémoire ne peut pas être paginée.** Elle n'est prise que s'il reste ensuite un huitième de la mémoire de la machine, et au moins 4 Gio.
- **Les fichiers projetés restent le défaut.** Le planificateur ne demande pas plus d'arènes qu'avant.
- **Les lectures directes passent par un tampon de chaque fil** : `O_DIRECT` vers cette mémoire échoue avec `EFAULT` sur amdgpu.
- `LOCALMIND_NO_DRIVER_ARENA=1` garde l'arène du processus, pour comparer.

## Mesures

Mistral 5 Nano, prompt de 838 jetons puis 125 jetons générés, `--vram 26`, même profil d'experts à chaque course. Trois bras à ordre
tournant, quatre tours ; le premier, perturbé par d'autres programmes, est écarté pour les trois. Médianes des trois autres :

| | Fichiers projetés | Arène du processus, 23 Gio | Arène du pilote, 23 Gio |
|---|---:|---:|---:|
| Lecture du prompt | 59,0 jetons/s | 57,7 jetons/s | 63,1 jetons/s |
| Génération | 25,3 jetons/s | 25,1 jetons/s | 24,7 jetons/s |
| Chargement | 9,4 s | 13,4 s | 18,0 s |
| Mémoire disponible, au plus bas | 73,4 Gio | 50,4 Gio | 50,6 Gio |

Les douze courses écrivent le même texte, avec les mêmes experts manqués et envoyés.

- La lecture du prompt gagne de 6 à 10 % sur l'arène du processus, et de 3 à 8 % sur les fichiers projetés.
- **La génération n'y gagne rien** : elle est de 1 à 2 % plus lente que par l'arène du processus dans les trois tours.
- Le chargement prend 3 à 5 s de plus que l'arène du processus, 5 à 10 s de plus que les fichiers projetés.

C'est pourquoi les fichiers projetés restent le défaut là où la mémoire suffit à les garder en cache.

## Alternatives écartées

- **En faire le défaut** : 23 Gio verrouillés et un chargement deux fois plus long, sans gain à la génération.
- **Lire par le cache de pages directement dans cette mémoire** : possible, mais chaque expert serait alors deux fois en mémoire, dans
  l'arène et dans le cache.

## Conséquences

- Les experts manquants calculés par la carte (#405) et les grands morceaux de prompt (#407) peuvent s'appuyer sur `hostBlocks()`.
- L'arène n'est pas remplie en arrière-plan au-delà de ce que fait déjà le préchauffage par le profil.
- Seul RADV sur RDNA 4 a été mesuré ; lavapipe exerce la voie en CI, sans rien dire de sa vitesse.
