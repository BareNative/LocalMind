# Cartes NVIDIA par CUDA

[Architecture](README.md) · [Protocole de mesure](mesures.md) · [ADR 0077](../adr/0077-embarquer-les-noyaux-cuda-compiles.md),
[ADR 0078](../adr/0078-rejouer-les-lancements-par-graphes-cuda.md)

`localmind --cuda` dit ce que montre le pilote de la machine. `--device-api cuda` demande au moteur de s'en servir ; quand CUDA
ne peut pas, Vulkan calcule et la raison est donnée.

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
