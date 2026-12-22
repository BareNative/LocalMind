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
