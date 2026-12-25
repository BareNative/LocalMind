# 0098. Calculer par Direct3D 12 avec le périphérique à flux, et compiler ses noyaux à la construction

- **Statut** : proposée
- **Date** : 2026-12-25
- **Tickets et PR liés** : #204, #194, #174

## Contexte

Sous Windows, LocalMind calcule par Vulkan, ou par CUDA sur demande. Une carte sans pilote Vulkan utilisable n'a que le processeur. #204
demande un chemin par Direct3D 12, qui fait partie du système, et une décision sur DirectML et WebGPU.

Le périphérique à flux (`ComputeStreams.cpp`, [ADR 0072](0072-metal-par-le-peripherique-a-flux.md)) demande à une API de la mémoire par
adresse, des flux ordonnés, des événements et des noyaux par nom. Direct3D 12 en donne l'essentiel :

| Demande de `lm.streams` | Direct3D 12 |
|---|---|
| Adresse d'un argument | adresse virtuelle d'un tampon, donnée à un descripteur racine |
| Flux ordonné | listes de commandes, avec une barrière UAV entre deux lancements |
| Événement, attente d'un flux par un autre | clôture (`ID3D12Fence`), signalée et attendue par les files |
| Durée entre deux événements | requêtes d'horodatage |

Une chose manque : HLSL ne sait pas lire à une adresse trouvée dans un tampon. Le périphérique n'en range qu'à un endroit, la table des
arènes d'experts, et il les obtient par `Context::kernelAddress()`.

## Décision

- Direct3D 12 sera un **contexte de `lm.streams`**, comme HIP, CUDA et Metal, dans un module `lm.d3d12`. Les noyaux sont récrits en HLSL,
  sous les mêmes noms.
- `kernelAddress()` y rendra l'**indice d'un descripteur**, que le noyau ouvre dans le tas (`ResourceDescriptorHeap`). Une arène fait
  1 Gio au plus : les décalages y tiennent sur 32 bits.
- Une carte doit donc avoir le **modèle de shader 6.6** et les **liaisons de niveau 3**. Les autres sont refusées, avec la raison.
- Les noyaux seront compilés en DXIL **pendant la construction**, par le `dxc` du SDK Windows, et embarqués. S'exécuter ne demande que
  Windows.
- `dxgi.dll` et `d3d12.dll` sont ouvertes au premier usage, dans le dossier du système. Sans elles, le module donne la raison.
- L'option est `LOCALMIND_D3D12`, active par défaut sous Windows : ses en-têtes sont dans le SDK que MSVC demande déjà.
- Une carte est réunie à celle que Vulkan montre par son **LUID et son masque de nœud** ([ADR 0044](0044-identite-des-accelerateurs.md)) :
  DXGI ne donne pas d'adresse PCI.
- **Vulkan reste le défaut.** Un autre choix demandera les mesures appariées de `docs/inference/mesures.md`.
- **DirectML et WebGPU ne sont pas retenus** à ce stade. Aucun des deux ne sera une dépendance.

## Alternatives écartées

- **Un périphérique Direct3D 12 écrit à part** : il faudrait tenir égaux les tickets, les programmes et le cache d'experts, déjà communs.
- **Compiler le HLSL à l'exécution** : `dxcompiler.dll` n'est pas dans Windows, il faudrait la livrer.
- **Traduire les shaders Vulkan** (SPIRV-Cross) : une dépendance de plus, et l'arithmétique d'un noyau traduit serait à vérifier tout autant.
- **Lier toutes les arènes à chaque lancement**, pour accepter le modèle de shader 6.0 : la signature racine est limitée à 64 mots, et le
  nombre d'arènes n'est pas fixe. À revoir si une carte à servir s'arrête avant 6.6.
- **DirectML** : il est en maintenance, et ne connaît ni MXFP4, ni le mélangeur GDP. Il ne servirait qu'aux produits denses, et sera
  réexaminé seulement si nos noyaux HLSL s'y montrent lents.
- **WebGPU** : aucun manque de couverture ne le demande aujourd'hui, et un moteur natif serait une dépendance.

## Conséquences

La découverte des cartes est livrée d'abord ; rien ne calcule encore par Direct3D 12. Un changement du périphérique à flux touchera une
API de plus, et un changement de noyau une langue de plus. DirectStorage (#174) aura un tampon Direct3D 12 où écrire.

WARP, le rastériseur de Windows, s'arrête au modèle de shader 6.2 sur le Windows 11 d'essai (build 22631). Il n'y remplacera pas lavapipe :
sans carte, les noyaux n'y seront pas testés. Reste à voir si celui de la machine Windows de la CI va jusqu'à 6.6.

Rien ici n'a été mesuré : ni le coût des descripteurs racine, ni celui des barrières. L'essai des produits denses dira si la
correspondance tient, et cette décision sera remplacée si elle ne tient pas.
