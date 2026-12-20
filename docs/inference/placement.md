# Aligner les données et distribuer le travail

[Vue d’ensemble](README.md) · [API](api.md) · [Validation](evolution.md)

## Quatre contrats mémoire indépendants

```mermaid
flowchart LR
  F["Fichier · tranche exacte"] --> D["Fenêtre de lecture directe"]
  D --> H["Vue hôte · préfixe retiré"]
  H -->|compatible| U["Vue partagée"]
  H -->|conversion amortie| P["Codes et échelles séparés"]
  P --> B["Arène GPU · base liée"]
  B --> L["Sous-vue · lignes et tuiles"]
  U --> L
```

| Niveau | Contrainte de validité | Optimisation à mesurer |
|---|---|---|
| Fichier | [DirectIo](../../src/core/DirectIo.cppm#L31) fixe 4 096 octets. Vérifier la contrainte du volume, du tampon et de la requête. Si incompatible, revenir à la lecture ordinaire. | Regrouper les plages voisines en comptant les octets superflus et le temps avant le premier expert prêt. |
| Hôte | Garantir adresse, durée de vie, type et alignement de chaque accès. Une vue sur des octets arbitraires se décode par copie sûre. | Essayer 64 et 128 octets pour les lignes chaudes. Isoler les compteurs écrits par plusieurs fils. Placer les pages par premier contact sur le nœud NUMA proche du contrôleur quand disponible. |
| Ressource | Interroger les contraintes de liaison de chaque allocation, puis celles de la vue. Sous Vulkan distinguer `VkMemoryRequirements::alignment`, `minStorageBufferOffsetAlignment` et la taille maximale exposée. | Lier une grande arène et indexer en interne quand les limites le permettent. Éviter de payer un alignement de descripteur par ligne. |
| Noyau | Décrire bloc logique, octets par bloc, pas physique, échelles et largeur d’accès. Vérifier la dernière transaction de chaque ligne. | Comparer accès scalaires, vectoriels et dispositions par tuile. Mesurer transactions, occupation et coût de réorganisation sur le programme entier. |

**Exemple vérifiable.** Pour une tranche de 6 000 octets à l’offset 4 100, lire [4 096, 12 288[ et retenir [4, 6 004[ dans le tampon. L’adresse utile est à +4 même si le tampon commence sur une page. En fin de fichier, 6 004 octets effectivement reçus suffisent, 6 003 indiquent une troncature. Ne jamais analyser la fin non initialisée.

```text
offset fichier     4096 4100                      10100       12288
lecture              |----|=========================|-----------|
vue utile                 |       6000 octets       |
copie alignée        |=========================|...|  pas 6016 si A=128
```

Pour une ligne de 6 000 octets, 6 016 = 47 × 128. Sur 1 024 lignes, le surcoût est de 16 Kio. Arrondir chaque ligne à 4 096 coûterait 2 192 Kio supplémentaires par rapport au format compact. Conserver le format du fichier intact. Pour Q4_K ou MXFP4, raisonner en blocs complets selon le décodeur, jamais en demi-octets indépendants. Une queue doit être masquée ou incluse dans une zone allouée et initialisée, avec un code de zéro valide pour le format et ses échelles.

### Construire et vérifier une tranche

1. Pour **la même origine** et des multiples imposés, calculer le PPCM par `(a / pgcd(a,b)) × b` avec contrôle avant multiplication. Le maximum suffit pour des puissances de deux. Une base mal alignée plus un offset multiple reste mal alignée. Contrôler séparément adresse effective, décalage relatif et pas. En cas de contraintes incompatibles, copier ou sélectionner une variante tolérante.
2. Refuser `A == 0`. Calculer `delta = (A - n % A) % A`, puis vérifier `delta <= limite - n` après validation de `n`. Contrôler aussi les produits dimensions × pas, les additions d’offsets et les conversions vers les types de l’API. Pour une vue non vide, valider `offset + (lignes - 1) × pas + largeurAccessible <= capacité` sans débordement.
3. [ComputeVulkan](../../src/core/ComputeVulkan.cpp#L1423) convertit une adresse en mots de 32 bits. Vérifier divisibilité par quatre et dernier indice représentable avant réduction. Segmenter aux limites de blocs si la plage du descripteur ou du shader est dépassée. Même contrôle sur les adresses en flottants de Program.
4. Si la mémoire Vulkan n’est pas cohérente, isoler les écrivains par `nonCoherentAtomSize`, étendre flush et invalidation aux atomes dans la plage mappée en respectant la fin d’allocation. Avant lecture hôte, établir la visibilité, attendre puis invalider. Une mémoire cohérente exige toujours l’ordre d’exécution. Voir les [limites](https://docs.vulkan.org/spec/latest/chapters/limits.html) et les [règles mémoire](https://docs.vulkan.org/spec/latest/chapters/memory.html).
5. Comparer coût initial de conversion et économie par utilisation. Une conversion de 4 ms économisant 20 µs devient avantageuse après 200 réutilisations si elle n’évince rien. Inclure l’occupation simultanée source et destination au pic.

### Budget physique

```text
budget disponible au lancement, après réserve système
├── poids persistants, métadonnées et répliques
├── KV au contexte admis, GDP, instantanés spéculatifs
├── pic des temporaires qui se chevauchent, y compris vision
├── anneaux de transfert, allocations du pilote et graphes
└── reste pour les experts, avec pas arrondis et lots en vol
```

Déduire uniquement les allocations futures si le budget est déjà net. En mémoire unifiée, attribuer un identifiant à chaque allocation physique partagée. Imputer une fois les vues communes et deux fois deux copies réelles. Comparer lecture directe partagée et copie privée sous charge CPU + GPU. Borner la RAM épinglée, recycler les tranches après le dernier consommateur et mesurer la pression système. En cas de pression, réduire d’abord prélecture et répliques. Renégocier explicitement une réduction de contexte.

## Topologie dirigée

```mermaid
flowchart TB
  S["SSD"] --> H0["RAM · NUMA 0"]
  H0 <--> H1["RAM · NUMA 1"]
  H0 <--> A["A · CUDA"]
  H0 <--> B["B · HIP"]
  H1 <--> C["C · CUDA"]
  A -.->|si validé| C
  A --- X["Même carte vue par Vulkan · budget A"]
```

Exemple de poste Linux. Fusionner les identités par UUID matériel comparable, LUID avec masque de nœud sous Windows ou adresse PCI complète vérifiée. Distinguer les partitions physiques et logiques. Si la correspondance est incertaine, exclure l’utilisation simultanée des vues ambiguës. Garder une seule API active par carte au départ.

Pour chaque sens et taille (4 Kio, 16 Kio, 256 Kio, taille réelle d’un expert, 64 Mio), mesurer latence fixe, débit, p50/p95 avec et sans calcul, dans les deux sens simultanément puis avec SSD actif. Identifier les liens qui partagent un port racine. Retenir une courbe par morceaux et les temps de file. Un lien inconnu passe par l’hôte si ce trajet est validé. Vérifier les données transférées et la visibilité par motif **avant** de chronométrer.

| Découpage | Communication | Quand l’essayer | Motif de rejet |
|---|---|---|---|
| Couches contiguës | Activation par frontière et éventuel retour de tête | Capacité insuffisante, cartes différentes | À un jeton, les étages s’additionnent. Le pipeline exige des morceaux ou requêtes indépendants. |
| Experts par propriétaire | Un latent par destination, sorties par expert | Branche indépendante, gros poids froids sur B | Attente du dernier expert ou concurrence avec les copies du tronc |
| Matrice par colonnes puis lignes | Concaténation ou réduction selon l’opérateur suivant | Gros préremplissage, interconnexion rapide | Collectives répétées, réduction numériquement différente, petit lot |
| Réplique par session | Routage initial puis aucune copie inter-carte | Conversations indépendantes, modèle tenant sur chaque carte | Double coût des poids et absence de gain sur une session seule |

### Plan initial et adaptation

1. Construire un plan CPU et chaque plan mono-GPU faisable. Estimer séparément premier jeton et latence inter-jetons. Comparer les plans sous le même plafond mémoire et le même contrat numérique.
2. Pour deux cartes et L couches, essayer les L−1 coupes dans les deux sens avec KV et GDP locaux. Pour davantage de cartes, à ordre fixé, minimiser `D[j,i] = min_k(D[j−1,k] + transfert(k) + temps_j(k+1..i))` sur segments admissibles. Initialiser le premier segment avec l’entrée, ajouter la tête et le retour final. Évaluer quelques ordres selon les liens. Pour le débit en pipeline, simuler le calendrier avec remplissage et vidage.
3. Pour chaque bloc MoE, partir du profil de fréquences et **des cooccurrences**. Estimer le temps critique économisé par octet déplacé ou répliqué en rejouant les routes. Trier sur ce gain marginal, réévaluer après chaque groupe placé. Répliquer un expert chaud seulement si cela réduit l’attente du dernier groupe. Réserver les emplacements utilisés jusqu’à la fin des lectures.
4. À chaque route, comparer calcul CPU, exécution locale et envoi groupé aux propriétaires disponibles. Départager de façon stable par identifiant. En mode reproductible, figer affectations, variantes et ordre. Réviser le plan entre requêtes si le gain dépasse la dispersion et amortit les migrations. Garder un plafond d’octets déplacés par jeton.
5. Pour une réduction collective, vérifier groupe, type, taille et ordre identiques sur tous les participants avant soumission. Réserver [NCCL](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html) ou [RCCL](https://rocm.docs.amd.com/projects/rccl/en/develop/what-is-rccl.html) aux groupes compatibles après discussion de dépendance. Pour CUDA + HIP, commencer par le relais hôte.

```mermaid
sequenceDiagram
  participant A as A · tronc
  participant H as Hôte · anneau
  participant B as B · experts
  A->>H: latent et rangs après routage
  par Calcul indépendant
    A->>A: mélangeur et experts locaux
  and Groupe distant
    H->>B: copie après signal de lecture
    B->>B: produits groupés
    B->>H: résultats indexés
    H->>A: copie après signal de retour
  end
  A->>A: mélange dans l’ordre du routeur
```

**Décision chiffrée, données fictives.** Latent de 2 048 flottants, trois experts sur B. Aller 8 Kio, retour 24 Kio. Par relais, quatre copies à 12 Go/s et 15 µs chacune coûtent environ 65,5 µs au total (64 Kio transférés). Avec 90 µs de calcul distant, 10 µs de coordination et 120 µs de mélangeur encore disponibles, il reste 45,5 µs exposées. Un CPU finissant à 140 µs n’en expose que 20. Il gagne même si B calcule plus vite. En revanche, transférer les trois poids de 3,3 Mio vers A prendrait au moins 865 µs à ce débit sur un seul lien. La décision change si les poids sont réutilisés.

Conserver les sorties individuelles pour préserver l’ordre de somme. Une réduction partielle distante constitue une autre variante arithmétique. En cas de perte de B, invalider ses tickets et répliques. Recalculer seulement les branches sans effet de bord depuis une entrée conservée. Si un état a pu changer, revenir au dernier instantané complet ou interrompre la requête avec diagnostic.
