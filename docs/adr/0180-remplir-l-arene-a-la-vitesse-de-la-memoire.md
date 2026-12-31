# 0180. Remplir l'arène à la vitesse de la mémoire

- **Statut** : proposée
- **Date** : 2026-12-31
- **Tickets et PR liés** : #403 ; prolonge l'[ADR 0169](0169-remplir-les-caches-pendant-les-premieres-requetes.md), l'[ADR 0100](0100-prendre-l-arene-des-experts-dans-la-memoire-du-pilote.md) et l'[ADR 0156](0156-precharger-aussi-les-experts-sans-historique.md)

## Contexte

Après un chargement, les 47 Go d'experts passent du disque à l'arène et à la carte. La première réponse les attend. Sur la machine de mesure, le disque (deux NVMe en RAID 0) donne 13,2 Go/s à huit lecteurs ; le remplissage
n'en tirait que 4,5 à 6, pour deux raisons :

- **Il demandait un lot, l'attendait, le copiait sur la carte, puis demandait le suivant.** Les lecteurs étaient sans travail la moitié du temps.
- **La mémoire du pilote refuse les lectures directes** : chaque lecteur lit dans un tampon, puis recopie. Une copie ordinaire lit d'abord chaque ligne qu'elle va écrire, et plafonne à 12 Go/s sur ce
  processeur, tous fils réunis. Des écritures qui ne passent pas par les caches en donnent 26.

## Décision

- **Le remplissage de fond a toujours trois lots d'avance**, celui qu'il met en place compris, sous les conditions de l'ADR 0169. Ailleurs, il reste lot par lot.
- **Les lecteurs recopient sans passer par les caches** (`reads::copyPastCache`) sur x86-64. Les autres processeurs gardent `memcpy`.
- `LOCALMIND_COPY_PAST_CACHE=0` rend la copie ordinaire, pour comparer. Les octets sont les mêmes.

## Mesures

Ryzen 9 3900X, DDR4, Radeon AI PRO R9700, Mistral 5 Nano, réglages par défaut. Mêmes textes avant et après.

| | Avant | Après |
|---|---:|---:|
| Remplissage complet, sans requête | 10 s | 6 s |
| Premier jeton, question posée dès que le serveur est prêt, 26 jetons | 6,0 ; 5,6 s | 4,5 ; 4,5 s |
| 2 077 jetons | 8,5 ; 8,7 s | 6,7 ; 6,8 s |
| 11 439 jetons, une course | 13,1 s | 11,1 s |

Séparément : les lots d'avance seuls ramènent le remplissage de 10 à 8 s, les écritures sans cache seules aussi.

## Alternatives écartées

- **Plus de lecteurs** (12, 16, 24) : aucun gain, avec ou sans ces changements. La mémoire vive est le frein, pas le disque.
- **Importer la mémoire du processus dans Vulkan**, pour y lire directement : écarté par l'[ADR 0051](0051-ne-pas-importer-l-arene-dans-vulkan.md), chaque envoi paierait la région.

## Conséquences

- Sur un disque plus lent que la mémoire, seuls les lots d'avance comptent.
- Le gain des écritures sans cache n'a été mesuré que sur ce processeur.
- Une requête qui arrive pendant le remplissage trouve jusqu'à trois lots de 32 experts en route, au lieu d'un.
