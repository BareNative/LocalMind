# Cartes NVIDIA par CUDA

[Architecture](README.md) · [Protocole de mesure](mesures.md) · [ADR 0077](../adr/0077-embarquer-les-noyaux-cuda-compiles.md),
[ADR 0078](../adr/0078-rejouer-les-lancements-par-graphes-cuda.md), [ADR 0206](../adr/0206-piloter-les-cartes-nvidia-par-cuda-par-defaut.md)

`localmind --cuda` dit ce que montre le pilote de la machine. Dans une construction qui l'inclut, le moteur s'en sert sans
qu'on le demande dès que le pilote montre la carte, sauf si le plan y fait vérifier les jetons de la tête MTP, ce que seul Vulkan sait faire.
`--device-api vulkan` impose Vulkan. Quand CUDA ne peut pas ouvrir la carte, Vulkan calcule et la raison est donnée.

## Files et événements

Les flux, les événements et la mémoire de transfert sont ceux de [HIP](hip.md#files-et-événements) : le même périphérique à flux les
tient. Deux choses sont propres à CUDA :

- **Erreurs différées.** Un noyau est lancé sans attendre : une faute n'est connue qu'à l'attente qui suit. Le pilote refuse alors CUDA
  à tout le processus, même dans un contexte neuf. Le périphérique est déclaré perdu, et Vulkan ouvre la carte à sa place.
- **Windows.** Avec le modèle de pilote WDDM, ce qu'un flux a reçu peut rester retenu tant que personne n'interroge le pilote. Chaque fin de
  soumission l'interroge donc aussitôt.

## Lancements rejoués par graphes

Des lancements qui se suivent sur un flux sont retenus jusqu'à ce que quelqu'un regarde ce flux ou lui donne autre chose. La
deuxième fois que la même suite de noyaux et de tailles revient, elle devient un graphe CUDA, que les fois suivantes rejouent.

- **Forme bornée** : la clé est le flux, les noyaux et leurs nombres de groupes. 64 graphes au plus sont gardés, le moins récemment
  utilisé part le premier. Une suite de moins de 8 lancements n'est pas mise en graphe.
- **Adresses capturées** : les arguments de chaque nœud sont comparés à ceux qui sont demandés, et mis à jour s'ils diffèrent. Un graphe
  ne calcule donc jamais avec les arguments d'une autre fois.
- **Mémoire rendue** : tous les graphes sont oubliés dès qu'une allocation ou un flux est rendu.

`LOCALMIND_CUDA_GRAPHS=0` revient aux lancements un par un, pour mesurer ce que les graphes apportent.

## Entre deux cartes

`peers`, dans la sortie de `--cuda`, dit pour chaque paire **ordonnée** ce que déclare le pilote (`cuDeviceCanAccessPeer`).
`localmind --cuda-copies [Mio]` fait les copies, dans les deux sens, et compare les octets arrivés à ceux qui sont partis :

- `direct` : de carte à carte. Refusé, avec la raison, quand le pilote ne donne pas l'accès ; `cuMemcpyPeer` passerait alors par
  l'hôte sans le dire.
- `host` : relais forcé par deux moitiés de 4 Mio de mémoire verrouillée. La seconde carte attend la première sans que l'hôte s'en mêle.

Avec une seule carte, les deux routes sont suivies de sa mémoire à sa mémoire. **Aucune machine d'essai n'a deux cartes NVIDIA** : le relais
y est donc exécuté, mais aucune copie directe entre deux cartes ne l'a été, et les paires ne sont vérifiées qu'avec des réponses simulées.

| RTX 4060 Ti, d'elle-même à elle-même | Windows, 256 Mio | Linux dans WSL, 9 Mio |
|---|---:|---:|
| `direct` (copie dans la carte) | 118 Go/s | 103 à 161 Go/s |
| `host` (relais) | 2,5 à 3,0 Go/s | 1,0 à 1,1 Go/s |

Les tailles diffèrent : les deux colonnes ne se comparent pas. Un autre programme se servait de la carte.

Le moteur n'utilise encore qu'une carte : rien de tout cela n'est sur son chemin.

## Ce que la lecture directe du disque trouverait ici (#174)

Rien n'est écrit pour GPUDirect Storage (`cuFile`). Ce que ce backend offre à #174, et ce qui manque :

- **Destination** : les emplacements d'experts sont dans des arènes de 1 Gio au plus, allouées par `cuMemAlloc`. Un emplacement est une
  adresse et une longueur fixes pour la vie du moteur.
- **Forme** : un emplacement réunit quatre plages du checkpoint, ni contiguës ni alignées sur 4096 octets dans le fichier. Il faut quatre
  lectures, ou une zone de passage.
- **Fin de lecture** : `Context::follow` fait attendre un événement à un flux ; il faut qu'une lecture en signale un.
- **Chemins pris en charge** : `cuFile` n'existe que sous Linux. Sous Windows, et sous Linux sans lui, le chemin reste la lecture directe
  dans l'arène de l'hôte puis la copie par la mémoire verrouillée, déjà testé.
- **Graphes** : une copie coupe une suite de lancements. Une lecture vers un emplacement n'invalide aucun graphe, puisque l'adresse ne
  change pas.

## Forme des noyaux

Les noyaux de `hip/*.hip` sont compilés pour CUDA ; `cuda/tiles.cu` s'y ajoute pour les produits à plusieurs vecteurs. Deux réglages ont été
choisis sur la RTX 4060 Ti, sous Windows, au quantile à 5 % de 57 lancements (un autre programme se servait de la carte) :

| Lignes par groupe | FP8 3072 × 3072 | FP8 768 × 3072 | FP8 8192 × 3072 | BF16 4096 × 4096 | BF16 4096 × 12288 |
|---|---:|---:|---:|---:|---:|
| **1** | 0,042 ms | 0,015 ms | 0,102 ms | 0,129 ms | 0,376 ms |
| 4 | 0,048 ms | 0,039 ms | 0,122 ms | 0,130 ms | 0,378 ms |
| 64 | 0,525 ms | 0,500 ms | 0,564 ms | 0,299 ms | 0,886 ms |

| Tuile, 32 vecteurs | FP8 3072 × 3072 | FP8 8192 × 3072 | BF16 4096 × 4096 | BF16 12288 × 4096 | BF16 4096 × 12288 |
|---|---:|---:|---:|---:|---:|
| 8 × 4 (celle de Metal) | 0,215 ms | 0,566 ms | 0,481 ms | 3,07 ms | 7,29 ms |
| **8 × 8** | 0,195 ms | 0,508 ms | 0,315 ms | 1,52 ms | 1,55 ms |

Les deux grandes matrices par tuiles de 8 × 4 ont varié de 3 à 7 ms d'une passe à l'autre.

### Matrices arrondies et passes de plusieurs jetons

`cuda/tiles.cu` calcule aussi les matrices BF16 du tronc arrondies sur un octet ou sur six bits ([ADR 0204](../adr/0204-calculer-les-matrices-arrondies-par-cuda.md)), et lit une
fois les poids pour deux à huit jetons, quel que soit leur format. « Speed of the steps of a GPU program », matrice de 9216 × 3072, RTX 4060 Ti, Windows, le
1er janvier 2027, temps d'un produit :

| Poids | 1 jeton | 2 jetons | 4 jetons | 8 jetons |
|---|---:|---:|---:|---:|
| BF16 | 209 µs | 210 µs | 212 µs | 366 µs |
| Un octet | 109 µs | 112 µs | 116 µs | 146 µs |
| Six bits | 86 µs | 128 µs | 135 µs | 188 µs |

À huit jetons, BF16 prend 219 µs par Direct3D 12 sur la même carte : la cause de l'écart n'a pas été trouvée, et dérouler les boucles de la tuile n'y change rien.

### Experts d'un prompt par groupes

CUDA compile aussi `hip/grouped.hip` : chaque expert d'un prompt est lu une fois pour tous les jetons qui l'ont choisi. Quand le pilote ne donne pas l'arène, les experts passent par un tampon de 64 blocs ([ADR 0205](../adr/0205-faire-passer-les-experts-d-un-prompt-par-un-tampon.md)). Mistral 5 Nano, prompt de 486 jetons, RTX 4060 Ti et 16 Go de RAM sous Windows : 21,6 s au lieu de 47,3 (médianes), la génération restant à quelques pour cent près.

## Couverture

| Opération | CUDA | Écart au processeur, sur la RTX 4060 Ti |
|---|---|---|
| Matrices du tronc arrondies sur un octet ou six bits | oui | les bits de BF16 sur les mêmes poids |
| Produits BF16 | oui | au plus 1,9e-5 |
| Produits FP8 | oui | les bits de BF16 sur les mêmes poids |
| Produits GGUF (`q8_0`, `q6_k`, `q4_k`) | oui | au plus 3,8e-7, relatif |
| Experts MXFP4 en flottants | oui | au plus 1,5e-5, pour des sorties jusqu'à 93 |
| Experts W4A8 en entiers | oui | au plus 3,1e-5, pour des sorties jusqu'à 92 |
| Mélangeur GDP, attention clairsemée, routage, sous-couches entières | oui | sorties identiques ; mémoire du GDP 1,7e-7 |
| Activation | oui | les bits du processeur, pour toutes les valeurs BF16 |
| Encodeur de vision | oui | au plus 9,9e-7, relatif |
| Moteur entier, modèle synthétique | oui | logits à 1,6e-7, comme avec Vulkan |
| Plusieurs cartes | non | |
| Lecture directe du disque (`cuFile`) | non (#174) | |

| Matériel et système | État |
|---|---|
| RTX 4060 Ti (`sm_89`), Windows 11, WDDM, pilote CUDA 13.4, kit 13.5 | essayé, moteur entier et vrai modèle |
| La même carte, Linux **dans WSL**, kit 13.3, GCC 16 | essayé, noyaux, programmes, graphes et copies ; **pas le moteur entier** |
| Linux natif avec une carte NVIDIA | **jamais exécuté** ; la CI y construit, démarre sans pilote et vérifie le repli |
| Turing, Ampere, Hopper, Blackwell | les noyaux compilent pour elles ; **jamais exécutés** |
| Capacité inférieure à 7.5, ou génération que le kit ne compile pas | refusées, avec leur capacité |
| Pilote absent, ou d'une version majeure plus ancienne que les en-têtes | Vulkan calcule et la raison est donnée |
| Carte que CUDA montre et que Vulkan ne montre pas (c'est le cas dans WSL) | non prise en charge : le moteur désigne sa carte par son indice Vulkan |
| macOS | non construit |

Scénarios du repli : « An engine asked for an API that cannot run computes with Vulkan and says why », que la CI exécute sans carte
NVIDIA, et « A CUDA kernel that fails is told by the wait that follows, and Vulkan takes over », à lancer seul avec
`LOCALMIND_TEST_LOST_GPU=1` parce qu'il fait perdre CUDA à son processus.

## Vitesse et mémoire

**Verdict du [protocole](mesures.md) : `inconclusive`.** CUDA est plus rapide, mais les deux bras n'écrivent pas le même texte jusqu'au
bout, et `adopt` n'est alors jamais donné. Vulkan était donc resté le défaut. Il ne l'est plus :
l'[ADR 0206](../adr/0206-piloter-les-cartes-nvidia-par-cuda-par-defaut.md) donne les mesures faites depuis.

Dix paires, le 25 décembre 2026, sur Mistral 5 Nano : Core i7-8700, 16 Go de RAM, RTX 4060 Ti 16 Go, Windows 11, pilote NVIDIA 617.42,
kit CUDA 13.5, niveau `quick` (deux prompts, 32 jetons écrits), arène d'experts de 2 Gio, graphes actifs. Médianes de chaque bras, puis
médiane des rapports CUDA/Vulkan des paires et son intervalle à 95 % :

| Métrique | Vulkan | CUDA | Rapport | Intervalle |
|---|---:|---:|---:|---:|
| **Écart entre jetons, p50** (principale) | 308 ms | 284 ms | 0,923 | 0,907 à 0,950 |
| Écart entre jetons, p95 (garde-fou) | 510 ms | 525 ms | 1,031 | 0,929 à 1,099 |
| Premier jeton, à chaud (garde-fou) | 40,6 s | 32,9 s | 0,817 | 0,799 à 0,828 |
| Temps par jeton, réponse entière | 1,63 s | 1,38 s | 0,847 | 0,828 à 0,863 |
| Lecture du prompt | 4,36 jetons/s | 5,38 jetons/s | 1,225 | 1,205 à 1,252 |
| Jetons utiles | 0,612 /s | 0,727 /s | 1,180 | 1,159 à 1,208 |

| Hors du verdict | Vulkan | CUDA |
|---|---:|---:|
| Chargement à froid, une course | 41,5 s | 37,4 s |
| Premier jeton à froid, une course | 66,3 s | 56,9 s |
| RAM, pic échantillonné | 12,4 Go | 12,4 Go |
| VRAM allouée (comptée) | 14,7 Go | 14,6 Go |
| Emplacements d'experts sur la carte | 2 181 | 2 146 |
| Attente des programmes, dix courses | 265 s | 113 s |
| Durée totale, dix courses | 1 106 s | 943 s |

- **Textes** : chaque bras répète le sien (`stable`), mais CUDA quitte Vulkan au jeton 27 du premier prompt et au jeton 29 du second. La
  cause n'a pas été cherchée. Les noyaux n'ont pas les mêmes bits, et le nombre d'emplacements d'experts différait, ce qui change aussi
  [le texte](mesures.md#avoir-deux-fois-le-même-texte) ; `--vram` le fixerait.
- **p95** : son intervalle contient 1. La mesure ne dit pas si les écarts les plus longs diffèrent.
- **Mémoire** : il restait environ 0,6 Gio de RAM libre aux deux relevés faits pendant les courses. Le modèle ne tient pas sur cette
  machine : chaque course a lu près de 85 Go sur le disque, et ces rapports ne valent pas pour une carte qui tiendrait tous les experts.

### Avant le protocole

Une course par ligne, 25 jetons de prompt, 40 jetons écrits, même machine et même arène, un autre programme sur la carte :

| Figure | Vulkan | CUDA, sans graphes |
|---|---:|---:|
| Écart entre jetons, p50 | 483 ms | 448 ms |
| Écart entre jetons, p95 | 598 ms | 583 ms |
| Premier jeton | 9,47 s | 9,16 s |
| Temps processeur | 1,4 s | 5,2 s |
| RAM, pic échantillonné | 7,7 Go | 8,6 Go |
| VRAM allouée (comptée) | 14,6 Go | 14,6 Go |
| Chargement | 65 s | 63 s |

Les deux y ont écrit le même texte. Une course par bras ne départage pas des écarts de cette taille : toujours sans graphes, quatre
autres courses de CUDA, de 64 jetons, ont donné un écart médian de 592 à 768 ms. Ce que les graphes y ajoutent est dans
l'[ADR 0078](../adr/0078-rejouer-les-lancements-par-graphes-cuda.md).

Produits seuls, une ligne par groupe, même carte et même quantile que plus haut :

| Produit | Windows, kit 13.5 | Linux dans WSL, kit 13.3 |
|---|---:|---:|
| FP8 3072 × 3072 | 0,042 ms | 0,040 ms |
| FP8 768 × 3072 | 0,015 ms | 0,013 ms |
| FP8 8192 × 3072 | 0,102 ms | 0,099 ms |
| BF16 4096 × 4096 | 0,129 ms | 0,130 ms |
| BF16 12288 × 4096 | 0,375 ms | 0,374 ms |
| BF16 4096 × 12288 | 0,376 ms | 0,376 ms |

Pour refaire la mesure appariée, sur une machine au repos (deux heures et demie sur celle-ci) :

```
localmind --benchmark mistralai/NemoChonk-Nano-95B-A7B-Preview --device-api vulkan --expert-ram 2 --against deviceApi=cuda --pairs 10
```

## Ce qui n'est pas mesuré

- La vitesse du processeur seul sur cette machine.
- Une comparaison appariée où CUDA et Vulkan écrivent le même texte.
- Le moteur entier sous Linux, faute de carte NVIDIA que Vulkan y montre.
- Les autres cartes, et plusieurs cartes ensemble.
- L'énergie et la température ; les horloges n'étaient pas fixées.
