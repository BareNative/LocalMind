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
par paires : un front d'onde lit donc des mots voisins en un accès. Si chaque invocation lit plutôt une plage de
colonnes, un front d'onde lit autant de lignes de cache qu'il a d'invocations. Les shaders BF16 et FP8 font de même quand un groupe
calcule moins de 64 lignes ([mesures](lignes.md)). Temps médians par HIP, sur une Radeon AI PRO
R9700, selon l'ordre et le nombre de lignes par groupe :

| Ordre, lignes par groupe | 20 FP8, 768 × 3072 | 20 FP8, 3072 × 3072 | 20 FP8, 8192 × 3072 | 32 BF16, 12288 × 4096 | 32 BF16, 4096 × 12288 |
|---|---:|---:|---:|---:|---:|
| Par plages, 64 (les shaders à 64 lignes) | 4,04 ms | 4,20 ms | 4,20 ms | 13,9 ms | 11,5 ms |
| Par plages, 4 | 0,37 ms | 0,85 ms | 2,10 ms | 15,6 ms | 122 ms |
| Par plages, 1 | 0,30 ms | 0,93 ms | 2,18 ms | 12,9 ms | 92,5 ms |
| À tour de rôle, 64 | 6,21 ms | 6,30 ms | 6,22 ms | 16,0 ms | 51,0 ms |
| À tour de rôle, 4 | 0,64 ms | 1,00 ms | 1,85 ms | 5,97 ms | 6,10 ms |
| **À tour de rôle, 1** | 0,30 ms | 0,98 ms | 2,05 ms | 5,69 ms | 5,72 ms |

Une seule course par ligne du tableau. Refaite plus tard, la dernière ligne a donné jusqu'à 35 % de moins en FP8 : les petits
écarts n'y prouvent donc rien. Seule RDNA 4 a été mesurée ; les autres familles prennent le même réglage sans l'avoir essayé.

Les sommes partielles ne sont pas toujours celles de `matvec_bf16.comp` : les derniers bits peuvent différer de ceux de Vulkan. L'écart avec le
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

## Depuis que le périphérique est partagé avec Metal

La PR #337 a mis le périphérique écrit pour HIP derrière un contexte abstrait (`lm.streams`), que Metal et CUDA prennent aussi. La
CI n'a pas de carte AMD : elle compile ce code sans l'exécuter. Il a été repris sur la R9700 le 23 décembre 2026, depuis `develop` à 1586473
(Linux 7.0, HIP 7.1.52801, GCC 16).

- **La suite passe** : 257 scénarios, aucun échec ; ceux qui demandent un modèle, un tokenizer ou une autre API sont sautés. Ceux de HIP, de `GpuStepTests.cpp` et de `GpuEngineTests.cpp` ont bien calculé sur la carte.
- **La vitesse n'a pas bougé** depuis 588d74b, le commit d'avant #337. Temps médians, deux courses alternées de chaque version :

| Travail | 588d74b | 1586473 |
|---|---:|---:|
| Aller-retour de 64 flottants | 33 µs | 33 µs |
| 20 produits FP8, 768 × 3072 | 238 µs | 238 µs |
| 20 produits FP8, 8192 × 3072 | 1,31 ms | 1,31 ms |
| 32 produits BF16, 4096 × 4096 | 1,31 ms | 1,29 ms |
| 32 produits BF16, 12288 × 4096 | 5,66 ms | 5,66 ms |
| 32 produits BF16, 4096 × 12288 | 5,77 ms | 5,77 ms |
| Un expert rangé | 257 µs | 255 µs |
| Dix experts, aller et retour | 157 µs | 157 µs |

  Une première paire, prise pendant qu'un autre programme se servait de la carte, est écartée. Vingt produits FP8 de 3072 × 3072 prennent 720 µs dans les
  deux versions, sauf une course de l'ancienne à 992 µs.
- **Un prompt répond** avec Mistral 5 Nano et la moitié des experts sur la carte (7152 sur 14336) : 120 jetons, 2398 experts manquants, dont 636
  rangés pendant que d'autres calculaient. 84 ms entre deux jetons en médiane, contre 55 ms par Vulkan juste après : l'écart que donnent les mesures appariées
  ci-dessous. Les deux réponses diffèrent après quelques phrases, comme deux réponses de Vulkan entre elles
  ([ADR 0035](../adr/0035-generation-gloutonne-et-etat-du-cache-d-experts.md)).

## Mesures appariées contre RADV

Dix paires, niveau `quick`, selon le [protocole](mesures.md), le 22 décembre 2026. Ryzen 9 3900X, 92 Gio de RAM, Radeon AI PRO
R9700, Linux 7.0, Mesa 26.2.4, HIP 7.1.52801, GCC 16.1. Un rapport sous 1 est à l'avantage de HIP pour les durées, au-dessus de
1 pour les vitesses. Vulkan calcule une ligne par groupe, son réglage sur cette carte ([mesures](lignes.md)).

### Mistral 5 Nano

| Métrique | Vulkan | HIP | Rapport HIP/Vulkan | Intervalle à 95 % |
|---|---:|---:|---:|---|
| Écart entre jetons, p50 (principale) | 57,6 ms | 84,0 ms | 1,449 | 1,421 à 1,483 |
| Écart entre jetons, p95 | 112,4 ms | 141,0 ms | 1,244 | 1,214 à 1,288 |
| Premier jeton, à chaud | 6,40 s | 6,47 s | 1,019 | 1,002 à 1,030 |
| Secondes par jeton, réponse entière | 0,270 | 0,296 | 1,096 | 1,076 à 1,110 |
| Lecture du prompt (jetons/s) | 27,6 | 27,5 | 0,985 | 0,974 à 1,000 |
| Jetons utiles par seconde | 3,70 | 3,38 | 0,912 | 0,901 à 0,930 |

Verdict : `reject`. HIP lit le prompt aussi vite, puis met 45 % de temps en plus entre deux jetons.

Aucun des deux bras n'écrit deux fois exactement les mêmes jetons (`stable: false`) : avec une partie des experts sur la carte, celui
qui calcule un expert change les derniers bits
([ADR 0035](../adr/0035-generation-gloutonne-et-etat-du-cache-d-experts.md)).

### Ministral 8B (dense, BF16)

| Métrique | Vulkan | HIP | Rapport HIP/Vulkan | Intervalle à 95 % |
|---|---:|---:|---:|---|
| Écart entre jetons, p50 (principale) | 45,4 ms | 42,4 ms | 0,932 | 0,914 à 0,949 |
| Écart entre jetons, p95 | 48,7 ms | 45,6 ms | 0,924 | 0,905 à 0,963 |
| Premier jeton, à chaud | 4,85 s | 4,65 s | 0,957 | 0,951 à 0,960 |
| Secondes par jeton, réponse entière | 0,196 | 0,186 | 0,949 | 0,944 à 0,953 |
| Lecture du prompt (jetons/s) | 35,4 | 37,0 | 1,045 | 1,041 à 1,051 |
| Jetons utiles par seconde | 5,11 | 5,38 | 1,054 | 1,050 à 1,059 |

Verdict : `adopt`. Les deux bras écrivent les mêmes jetons, à chaque course.

### Contre Vulkan à 64 lignes par groupe

C'était le réglage de Vulkan quand l'[ADR 0070](../adr/0070-hip-reste-au-choix-de-l-utilisateur.md) a été écrite. Ces rapports de HIP
à Vulkan viennent d'une autre série, le même jour :

| Métrique | Mistral 5 Nano | Ministral 8B |
|---|---:|---:|
| Écart entre jetons, p50 (principale) | 0,929 | 0,419 |
| Écart entre jetons, p95 | 1,107 | 0,436 |
| Premier jeton, à chaud | 0,580 | 0,387 |
| Jetons utiles par seconde | 1,525 | 2,534 |
| Verdict | `reject` | `adopt` |

L'essentiel de l'avance de HIP venait donc de l'ordre de lecture et du découpage des shaders, et non de l'API.

### Attentes et mémoire

Sommes sur les courses mesurées de chaque bras, contre Vulkan à une ligne par groupe. Ces temps ne s'additionnent pas
([détail](mesures.md#ce-que-coûtent-les-soumissions-au-périphérique)).

| Figure | Nano, Vulkan | Nano, HIP | Ministral 8B, Vulkan | Ministral 8B, HIP |
|---|---:|---:|---:|---:|
| Durée des courses | 197,4 s | 223,0 s | 125,2 s | 118,9 s |
| Attente des programmes | 91,2 s | 106,8 s | – | – |
| Attente des experts | 14,3 s | 17,5 s | – | – |
| Attente des soumissions immédiates | 32,9 s | 15,7 s | 104,7 s | 99,5 s |
| Enregistrement et lancement | 36,9 s | 61,3 s | 2,5 s | 2,4 s |
| Carte sans travail connu (borne inférieure) | 52,2 s | 76,2 s | 20,5 s | 19,3 s |
| RAM, pic échantillonné | 42,5 Go | 42,7 Go | 15,4 Go | 15,4 Go |
| VRAM allouée (comptée) | 30,7 Go | 30,5 Go | 15,0 Go | 15,0 Go |
| Chargement à froid (une mesure) | 9,5 s | 10,6 s | 5,9 s | 6,9 s |

Sur Nano, HIP passe plus de temps à lancer : un programme y est une suite de lancements un par un, là où Vulkan soumet un tampon de
commandes entier.

## Ce qui n'est pas mesuré

- Les autres familles de cartes, et plusieurs cartes ensemble.
- Les modèles GGUF, dont les produits ont seulement été comparés à ceux du processeur.
- L'énergie et la température ; les horloges n'étaient pas fixées.
