# Cartes AMD par HIP

[Architecture](README.md) · [Protocole de mesure](mesures.md) · [ADR 0060](../adr/0060-ouvrir-le-runtime-hip-a-l-execution.md)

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
