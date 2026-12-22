# Cartes AMD par HIP

[Architecture](README.md) · [Protocole de mesure](mesures.md) · [ADR 0060](../adr/0060-ouvrir-le-runtime-hip-a-l-execution.md), [ADR 0070](../adr/0070-hip-reste-au-choix-de-l-utilisateur.md)

`localmind --hip` dit ce que montre le runtime de la machine. `--device-api hip` demande au moteur de s'en servir ; quand HIP
ne peut pas, Vulkan calcule et la raison est donnée.

## Files et événements

| Objet | Rôle |
|---|---|
| Flux principal | Les programmes et les soumissions attendues aussitôt : produits, copies, encodeur de vision |
| Flux des experts | Les lots d'experts, qui avancent à côté du mélangeur (ADR 0015) |
| Événement par soumission | La fin d'un ticket (ADR 0053), et les durées des parties d'un programme |

Un seul programme est en vol. Le moteur attend chacun avant d'écrire le suivant : en garder plusieurs prendrait de la mémoire
hôte sans rien recouvrir. Les scénarios des tickets (`GpuStepTests.cpp`) passent sur HIP comme sur Vulkan.

## Mémoire de transfert

Les poids et les experts passent par une zone verrouillée de 64 Mio, celle que compte déjà le plan de placement
(`stagingBytes`, ADR 0045). Chaque programme garde de quoi porter ses propres entrées et sorties, et l'encodeur de vision a une
zone à lui, rendue après l'image.

## Entre deux cartes

`peers`, dans la sortie de `--hip`, a une entrée par paire **ordonnée** de cartes que LocalMind sait utiliser : `from` peut-elle
lire et écrire la mémoire de `to` (`hipDeviceCanAccessPeer`), par quel lien et en combien de sauts
(`hipExtGetLinkTypeAndHopCount`), sinon pourquoi. Les deux sens sont demandés séparément. C'est ce que déclare le runtime, pas
une mesure : aucune copie n'est faite, et le moteur n'utilise encore qu'une carte.

La machine d'essai n'a qu'une carte AMD : les paires n'y sont vérifiées qu'avec des réponses simulées.

## Ce que hipFile demanderait

La lecture directe du disque vers la carte appartient à #174. Rien n'est écrit ici, et hipFile n'est pas installé sur la machine
d'essai. Voici ce que ce backend offre et ce qui manque :

- **Destination** : les emplacements d'experts sont dans des arènes de 1 Gio au plus, allouées par `hipMalloc`. Un emplacement
  est une adresse et une longueur fixes pour la vie du moteur.
- **Forme** : un emplacement réunit quatre plages du checkpoint (codes et échelles des deux matrices). Elles ne se suivent pas
  dans le fichier et n'y sont pas alignées sur 4096 octets : une lecture directe en demanderait quatre, ou une zone de passage.
- **Fin de lecture** : le flux des experts devrait attendre la lecture. L'attente d'un événement par un flux existe
  (`Context::follow`) ; il faudrait qu'une lecture en signale un.
- **Annulation** : un emplacement ne peut être repris qu'une fois la lecture finie, ce que les propriétés retenues d'un ticket
  (ADR 0053) savent exprimer.

## Ordre de lecture des poids

Un groupe de 64 invocations calcule une ligne d'une matrice BF16 ou FP8. Ses invocations prennent les colonnes à tour de rôle,
par paires : un front d'onde lit donc des mots voisins en un accès. Les shaders donnent plutôt à chaque invocation une plage de
colonnes, et un front d'onde y lit autant de lignes de cache qu'il a d'invocations. Temps médians par HIP, sur une Radeon AI PRO
R9700, selon l'ordre et le nombre de lignes par groupe :

| Ordre, lignes par groupe | 20 FP8, 768 × 3072 | 20 FP8, 3072 × 3072 | 20 FP8, 8192 × 3072 | 32 BF16, 12288 × 4096 | 32 BF16, 4096 × 12288 |
|---|---:|---:|---:|---:|---:|
| Par plages, 64 (les shaders) | 4,04 ms | 4,20 ms | 4,20 ms | 13,9 ms | 11,5 ms |
| Par plages, 4 | 0,37 ms | 0,85 ms | 2,10 ms | 15,6 ms | 122 ms |
| Par plages, 1 | 0,30 ms | 0,93 ms | 2,18 ms | 12,9 ms | 92,5 ms |
| À tour de rôle, 64 | 6,21 ms | 6,30 ms | 6,22 ms | 16,0 ms | 51,0 ms |
| À tour de rôle, 4 | 0,64 ms | 1,00 ms | 1,85 ms | 5,97 ms | 6,10 ms |
| **À tour de rôle, 1** | 0,30 ms | 0,98 ms | 2,05 ms | 5,69 ms | 5,72 ms |

Une seule course par ligne du tableau. Refaite plus tard, la dernière ligne a donné jusqu'à 35 % de moins en FP8 : les petits
écarts n'y prouvent donc rien. Seule RDNA 4 a été mesurée ; les autres familles prennent le même réglage sans l'avoir essayé.

Les sommes partielles ne sont plus celles de `matvec_bf16.comp` : les derniers bits diffèrent de ceux de Vulkan. L'écart avec le
processeur reste du même ordre, et FP8 donne toujours les bits de BF16 sur les mêmes poids. Pour refaire ces mesures :
`LOCALMIND_TEST_TIMING=1 build/localmind_tests --exact "Speed of a device through each API that drives it"`.

## Couverture

| Opération | HIP | Écart relatif au processeur, sur la R9700 |
|---|---|---|
| Produits BF16 | oui | au plus 1,9e-5 |
| Produits FP8 | oui | les bits de BF16 sur les mêmes poids |
| Produits GGUF (`q8_0`, `q6_k`, `q4_k`) | oui | au plus 3,8e-7 |
| Experts MXFP4 en flottants | oui | au plus 1,5e-5 |
| Experts W4A8 en entiers | oui, si la famille a l'instruction | au plus 3,1e-5 |
| Mélangeur GDP, attention clairsemée, routage, sous-couches entières | oui | sorties identiques ; mémoire du GDP 1,7e-7 |
| Activation | oui | les bits du processeur, pour toutes les valeurs BF16 |
| Encodeur de vision | oui | au plus 2,2e-6 |
| Plusieurs cartes | non | |
| Lecture directe du disque (hipFile) | non (#174) | |

| Matériel et système | État |
|---|---|
| RDNA 4, `gfx1201`, Linux, HIP 7.1 | essayé et mesuré, sur une seule carte |
| CDNA 1 à 4, RDNA 2 et 3, autres RDNA 4 | les noyaux compilent (`hiprtc`) ; **jamais exécutés** |
| RDNA 1, Vega 10 et 20, plus anciens | refusés par leur nom |
| Runtime HIP d'une autre version majeure que les en-têtes | refusé, avec la raison |
| Runtime absent, ou sans `hiprtc` | Vulkan calcule et la raison est donnée |
| Carte que HIP montre et que Vulkan ne montre pas | non prise en charge : le moteur désigne sa carte par son indice Vulkan |
| Windows, macOS | non construit |

Le repli est montré par le scénario « An engine asked for HIP where it cannot run computes with Vulkan and says why », que la CI
exécute avec le vrai runtime et sans carte AMD. Les autres jobs de la CI construisent et testent LocalMind sans HIP.

## Mesures appariées contre RADV

Dix paires, niveau `quick`, selon le [protocole](mesures.md), le 22 décembre 2026. Ryzen 9 3900X, 92 Gio de RAM, Radeon AI PRO
R9700, Linux 7.0, Mesa 26.2.4, HIP 7.1.52801, GCC 16.1. Un rapport sous 1 est à l'avantage de HIP pour les durées, au-dessus de
1 pour les vitesses.

### Mistral 5 Nano

| Métrique | Vulkan | HIP | Rapport HIP/Vulkan | Intervalle à 95 % |
|---|---:|---:|---:|---|
| Écart entre jetons, p50 (principale) | 86,9 ms | 80,7 ms | 0,929 | 0,919 à 0,954 |
| Écart entre jetons, p95 | 127,1 ms | 139,5 ms | 1,107 | 1,090 à 1,140 |
| Premier jeton, à chaud | 11,03 s | 6,40 s | 0,580 | 0,579 à 0,582 |
| Secondes par jeton, réponse entière | 0,444 | 0,291 | 0,656 | 0,653 à 0,660 |
| Lecture du prompt (jetons/s) | 16,0 | 27,8 | 1,732 | 1,725 à 1,734 |
| Jetons utiles par seconde | 2,25 | 3,43 | 1,525 | 1,514 à 1,531 |

Verdict : `reject`. HIP remet la moitié de jetons en plus par seconde, mais ses écarts les plus longs s'allongent de 11 %, au-delà
des 5 % que tolère le garde-fou. La cause de ces écarts n'a pas été cherchée.

Les sorties des deux bras diffèrent, et aucun n'écrit deux fois exactement les mêmes jetons (`stable: false`), Vulkan compris :
avec une partie des experts sur la carte, celui qui calcule un expert change les derniers bits
([ADR 0035](../adr/0035-generation-gloutonne-et-etat-du-cache-d-experts.md)). Le protocole ne donnerait donc pas `adopt`, même sans
ce garde-fou.

### Ministral 8B (dense, BF16)

| Métrique | Vulkan | HIP | Rapport HIP/Vulkan | Intervalle à 95 % |
|---|---:|---:|---:|---|
| Écart entre jetons, p50 (principale) | 95,9 ms | 40,2 ms | 0,419 | 0,412 à 0,428 |
| Écart entre jetons, p95 | 99,7 ms | 43,4 ms | 0,436 | 0,421 à 0,457 |
| Premier jeton, à chaud | 11,93 s | 4,62 s | 0,387 | 0,386 à 0,389 |
| Secondes par jeton, réponse entière | 0,465 | 0,184 | 0,395 | 0,392 à 0,397 |
| Lecture du prompt (jetons/s) | 14,4 | 37,2 | 2,581 | 2,568 à 2,589 |
| Jetons utiles par seconde | 2,15 | 5,44 | 2,534 | 2,519 à 2,549 |

Verdict : `adopt`. Les deux bras écrivent les mêmes jetons, à chaque course.

### Contre des shaders Vulkan à quatre lignes par groupe

Les shaders Vulkan calculent 64 lignes par groupe, ce qui laisse une partie de la carte sans travail sur les petites matrices. Une
copie d'essai, qui n'est pas dans LocalMind, en calcule quatre. Rapports de HIP à cette copie :

| Métrique | Mistral 5 Nano | Ministral 8B |
|---|---:|---:|
| Écart entre jetons, p50 (principale) | 0,953 | 0,586 |
| Écart entre jetons, p95 | 1,115 | 0,580 |
| Premier jeton, à chaud | 0,693 | 0,413 |
| Jetons utiles par seconde | 1,312 | 2,268 |
| Verdict | `reject` | `adopt` |

**Sur Nano, cette comparaison n'est pas fiable.** Le même jour, contre des noyaux HIP plus anciens, la copie d'essai avait un écart
médian de 64,7 ms et non de 86,7 ms : à cette vitesse, elle remettrait les jetons plus vite que HIP. Les horloges de la carte étaient
laissées au pilote, et celle de la mémoire variait de 96 à 1258 MHz pendant de courts essais ; c'est une cause possible, non
vérifiée. Vulkan tel qu'il est n'a pas varié ainsi (87,7 puis 86,9 ms).

### Attentes et mémoire

Sommes sur les courses mesurées de chaque bras, contre Vulkan tel qu'il est. Ces temps ne s'additionnent pas
([détail](mesures.md#ce-que-coûtent-les-soumissions-au-périphérique)).

| Figure | Nano, Vulkan | Nano, HIP | Ministral 8B, Vulkan | Ministral 8B, HIP |
|---|---:|---:|---:|---:|
| Durée des courses | 304,8 s | 214,8 s | 297,8 s | 117,5 s |
| Attente des programmes | 165,0 s | 107,4 s | – | – |
| Attente des experts | 34,6 s | 17,5 s | – | – |
| Attente des soumissions immédiates | 48,0 s | 15,3 s | 276,8 s | 98,6 s |
| Enregistrement et lancement | 35,6 s | 53,9 s | 2,7 s | 2,3 s |
| Carte sans travail connu (borne inférieure) | 50,3 s | 68,0 s | 21,0 s | 18,9 s |
| RAM, pic échantillonné | 42,6 Go | 42,5 Go | 15,4 Go | 15,4 Go |
| VRAM allouée (comptée) | 30,8 Go | 30,6 Go | 15,0 Go | 15,0 Go |
| Chargement à froid (une mesure) | 9,8 s | 10,0 s | 11,6 s | 12,3 s |

Sur Nano, HIP attend moins partout, mais passe plus de temps à lancer : un programme y est une suite de lancements un par un, là où
Vulkan soumet un tampon de commandes entier.

## Ce qui n'est pas mesuré

- Les autres familles de cartes, et plusieurs cartes ensemble.
- Les modèles GGUF, dont les produits ont seulement été comparés à ceux du processeur.
- L'énergie et la température ; les horloges n'étaient pas fixées.
