# Inférence locale sur plusieurs accélérateurs

Étude du 21 décembre 2026 sur `4d92914` · [Décision proposée](../adr/0037-plan-execution.md) · [Architecture existante](../ARCHITECTURE.md)

**Première expérience recommandée** — rejouer un bloc NemoChonk avec le même routage et les mêmes poids, en faisant varier uniquement les attentes hôte sous Vulkan. Puis porter ce bloc sur Metal et CUDA. Le gain recherché est le temps retiré entre deux jetons émis, y compris les défauts de cache. Un produit plus rapide peut ralentir la génération si ses temporaires évincent des experts ou si son lancement interrompt le mélangeur.

| Question | Étude |
|---|---|
| Comment choisir entre les API natives et Vulkan ? | [Moteurs, publications et couverture des API](etat-de-l-art.md) |
| Quels objets traversent la frontière C++ ? | [Contrats, migration de Program et évolutions du C++](api.md) |
| Où aligner, où copier, comment répartir ? | [Mémoire et exécution multi-GPU](placement.md) |
| Que coûte une autre disposition que celle du checkpoint ? | [Surcoût mémoire et réutilisation nécessaire](dispositions.md) |
| Dans quel ordre investir et quand renoncer ? | [Expériences, tests et déploiement](evolution.md) |
| Que rejouer pour comparer des caches ? | [Enregistrement des routes](routes.md) |
| Que fait le backend des cartes AMD ? | [HIP](hip.md) |
| Que fait le backend des cartes NVIDIA ? | [CUDA](cuda.md) |
| Combien de lignes un groupe de travail Vulkan calcule-t-il ? | [Lignes par groupe](lignes.md) |
| Comment un produit Vulkan lit-il ses poids ? | [Blocs de 16 octets](blocs.md) |
| Que fait le backend des puces Apple ? | [Metal](metal.md) |
| Que montre Direct3D 12 des cartes de Windows ? | [Direct3D 12](d3d12.md) |
| Comment comparer deux configurations, et qu'a-t-on mesuré ? | [Protocole apparié](mesures.md), [rapports](rapports.md) |
| Un chemin plus rapide calcule-t-il encore aussi bien ? | [Marges de qualité](qualite.md) |
| Comment comparer LocalMind à un autre moteur ? | [Comparaison par l'API](comparaison.md) |
| Qu'est-ce que LocalMind choisit selon le matériel ? | [Choix](choix.md) |
| Comment lire les experts plus vite, et comment le mesurer ? | [Lectures des experts](lectures.md) |
| Qu'a-t-on mesuré des lectures, et qu'a-t-on écarté ? | [Références et pistes](lectures-bilan.md) |
| Que reprendre de l'implémentation de référence ? | [Ce que le fork vLLM de Mistral 5 apporte au moteur](fork-vllm.md) |

## Où le temps peut partir aujourd’hui

```mermaid
flowchart TD
  H["lm.hw · inventaire et sondes"] --> P["lm.plan · une Machine"]
  P --> O["options.gpu · indice Vulkan"]
  O --> N["NemoChonk"]
  O --> D["Dense"]
  D --> C["Device · matrices et programmes"]
  N --> C
  N --> R["Profil et admission"]
  R --> E["Store · lots retenus en RAM"]
  E <--> S["SSD · lecture directe"]
  E --> K["CPU · experts absents"]
  E --> C
  C --> V["Vulkan · arènes et commandes"]
  K --> J["Remise en ordre et mélange"]
  V --> J
```

| Observation vérifiable | Effet à isoler | Modification minimale |
|---|---|---|
| [describe](../../src/core/PlannerImpl.cpp#L77) filtre les indices Vulkan et choisit la plus grande mémoire. Le débit GPU vaut par défaut 150 Go/s ou 1,5 fois le débit RAM selon le cas. | Un second GPU ou un petit GPU rapide disparaît avant la comparaison. Le débit de copie ne prédit pas celui du décodage. | Conserver tous les candidats jusqu’au calcul du coût. Distinguer estimation et mesure par forme. |
| [Dense](../../src/core/EngineDense.cpp#L317) ouvre directement un indice et consulte le budget Vulkan, avec 8 Gio de secours. [Device](../../src/core/Compute.cppm#L184) réunit vision, produits, programmes et experts. | Même un backend dense doit aujourd’hui exposer les opérations MoE. Un budget inconnu peut conduire à un plan irréalisable. | Déplacer le budget dans la découverte, négocier des sous-graphes et tenter une réservation avant chargement. |
| [Program](../../src/core/Compute.cppm#L55) connaît déjà les états et les dépendances mémoire. [run](../../src/core/ComputeVulkan.cpp#L595) groupe les transferts et attend en fin de programme. | Le coût dépend des frontières de programme. Compter une synchronisation par shader surestimerait le problème. | Tracer séparément attente CPU, travail GPU et temps pendant lequel le GPU manque de commandes. |
| [submitCached et collectCached](../../src/core/EngineNemoChonk.cpp#L1880) conservent le rang de routage, construisent des vecteurs et recopient les sorties. [submitExperts](../../src/core/ComputeVulkan.cpp#L744) protège la réutilisation par une clôture. | Le chevauchement existe. Une file supplémentaire ne sert que si du travail indépendant attend. | Réutiliser les tableaux par session, comparer une et deux tranches en vol, compter les octets recopiés. |
| [Store](../../src/core/ExpertStore.cppm#L58) dimensionne chaque emplacement sur la plus grande plage arrondie. [admit](../../src/core/EngineNemoChonk.cpp#L1904) limite les remplacements. | La capacité utile dépend du format physique et du débit de renouvellement. | Imputer aussi la conversion, les répliques et les lectures en vol au budget. |

## Calculer une borne avant de choisir un noyau

D’après les [dimensions du checkpoint](../ARCHITECTURE.md#mistral-5-nano), 28 × 10 × 3,3 Mio ≈ 924 Mio de poids routés par jeton si chaque expert sélectionné est lu une fois. À 1 % de défauts nécessitant réellement le SSD, cela représente encore 9,24 Mio en moyenne. À **3 Gio/s supposés**, le service prend déjà 3,0 ms avant latence des lectures. Un défaut VRAM peut être un succès RAM. Mesurer ces deux événements séparément.

Les 6,5 Gio du tronc et 1,5 Gio de tête donnent, pour un balayage complet sans réutilisation à **300 Gio/s supposés**, 26,7 ms de trafic. Ce scénario exclut activations, états, copies et calcul. Ne pas additionner ces durées quand les ressources travaillent simultanément. Pour chaque phase, comparer temps observé et borne `max(octets / débit soutenu, opérations / débit de calcul soutenu)` avec le même format. Un écart impose de regarder la chronologie avant de conclure à une saturation.

```mermaid
flowchart LR
  X["Entrée du bloc"] --> R["Routeur"]
  X --> M["GDP ou attention + branche partagée"]
  R --> A["Experts locaux"]
  R --> B["Latent vers autre GPU puis retour"]
  R --> C["RAM ou SSD puis CPU"]
  A --> J["Jointure par rang"]
  B --> J
  C --> J
  M --> F["Résidu du bloc"]
  J --> F
```

Pour la partie indépendante d’un bloc, estimer `max(T_mélangeur, T_route + max(T_local, T_distant, T_CPU)) + T_jointure`. Les branches incluent leurs files et leurs copies. Si elles partagent le bus ou les unités de calcul, utiliser les temps **en concurrence**. Vérifier ce modèle sur la trace réelle, car certains chemins sérialisent la soumission. Enlever 2 ms à une branche déjà masquée ne change rien au jeton.

## Cible par régime

- **Décodage dense à une séquence** — conserver poids et KV près des produits. Fusionner dépaquetage GGUF et produit matrice-vecteur. Comparer à la décompression permanente en incluant la perte de contexte maximal. Une tête vocabulaire distante peut imposer le retour de tous les logits selon l’échantillonnage demandé.
- **Préremplissage** — grouper les colonnes d’entrée en matrices, découper le contexte selon la mémoire des temporaires, grouper les jetons par expert puis inverser la permutation. Conserver l’ordre temporel de GDP et le masque causal. Mesurer séparément la vision, libérer ses temporaires avant de regarnir les experts.
- **Décodage MoE** — garder sur place le programme complet lorsque tout réside. En résidence partielle, faire partir les latents dès le routage, préférer le calcul au déplacement des poids pour les experts rarement réutilisés.
- **Vérification spéculative** — partager les lectures des projections entre positions, conserver les points de restauration GDP et KV. L’[ADR 0036](../adr/0036-mtp-sur-gpu-mesures-et-seuil.md) mesure une passe de deux à 2,4 fois le coût unitaire pour un seuil proche de 1,5 sur la R9700. Les autres cartes exigent leur propre mesure.
- **Plusieurs conversations** — n’introduire pagination KV et ordonnancement par lots continus qu’après mesure des files, de la fragmentation et du délai du premier jeton. L’état récurrent GDP exige un instantané au préfixe partagé. Une table de pages KV seule ne suffit pas.

Les chiffres calculés ici sont des scénarios de dimensionnement. Les seules observations de performance reprises du projet proviennent des ADR. Aucun nouveau backend n’est livré par cette étude.
