# État de l’art et choix des backends

[Architecture](README.md) · [API](api.md) · [Expériences](evolution.md) · Sources consultées le 21 décembre 2026

## Ce que les moteurs permettent de tester

Les comparaisons portent sur des mécanismes. Les débits publiés changent avec le matériel, les modèles, le nombre de clients et la précision. Ils ne constituent pas un classement pour NemoChonk.

| Moteur | Mécanisme documenté | Expérience transférable et limite |
|---|---|---|
| [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md) | Plusieurs modes de répartition et proportions configurables | Comparer couches et découpage tensoriel sur le même GGUF dense. Mesurer aussi mémoire du contexte et coût des frontières. Les poids GGUF seuls ne valident pas GDP. |
| [KTransformers](https://github.com/kvcache-ai/ktransformers) et [Fiddler](https://arxiv.org/abs/2402.07033) | Coopération CPU/GPU pour les MoE | Comparer calcul d’un expert froid en RAM et transfert de ses poids. Inclure la concurrence avec les fils de lecture et les autres experts. |
| [vLLM](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment/) | Rééquilibrage des affectations d’experts selon la charge | Comparer histogramme statique et répliques ajustées sur changement de sujet. À un seul jeton, le coût de migration risque de dépasser l’économie. |
| [TensorRT-LLM](https://nvidia.github.io/TensorRT-LLM/1.3.0/features/parallel-strategy.html) | Combinaisons de parallélismes tensoriel et expert, contraintes de réplication KV | Modéliser les octets KV répliqués pour peu de têtes avant d’accepter une coupe. Les stratégies pour grands domaines NVLink ne se transposent pas directement à PCIe. |
| [SGLang](https://arxiv.org/abs/2312.07104) | RadixAttention partage les préfixes | Mesurer le taux de préfixes effectivement réutilisables. Inclure tokens, images préparées, modèle, état récurrent et politique numérique dans la clé. Isoler les sessions non autorisées à partager. |
| [MLX](https://ml-explore.github.io/mlx/build/html/usage/lazy_evaluation.html) | Construction différée du calcul | Comparer un bloc dense évalué en une fois à Metal direct. Lire un scalaire hôte au milieu du bloc peut forcer une évaluation. Chronométrer jusqu’au résultat disponible. |

## Publications à reproduire, par problème

- **Trafic des poids** — [MoE-Infinity](https://arxiv.org/abs/2401.14361) exploite les traces d’activation pour l’offload. Tester une prélecture bornée par les coactivations face au profil actuel. Rapporter octets inutiles, taux d’arrivée avant consommation et impact sur le p95. [ATSInfer](https://arxiv.org/abs/2607.10183) associe placement statique et transferts dynamiques sur matériel grand public. Comparer à un plan figé avec le même pic RAM.
- **Hétérogénéité** — [PRIMA.CPP](https://arxiv.org/abs/2504.08791) modélise calcul, communication et stockage sur machines domestiques différentes. Remplacer le réseau de son expérience par les chemins locaux mesurés. [Alcor](https://arxiv.org/abs/2612.16088), prépublication de décembre 2026, étudie l’assistance CPU pour les experts chauds qui retardent les autres rangs. Tester ce cas séparément du calcul CPU d’experts absents. Une CPU déjà saturée par les défauts de cache a peu de marge.
- **Attention et contexte** — [PagedAttention](https://arxiv.org/abs/2309.06180) cible l’espace KV perdu en service concurrent. Mesurer les pages réellement évitées face au coût d’indirection. [FlashAttention-4](https://arxiv.org/abs/2603.05451) spécialise l’ordonnancement pour le matériel récent. Commencer par attention dense et vision. Pour l’attention sparse, compter aussi sélection top-k et lectures irrégulières. Vérifier les arrondis du softmax.
- **Spéculation** — [Leviathan et al.](https://arxiv.org/abs/2211.17192) décrivent la vérification parallèle et la correction de l’échantillonnage. Distinguer gain de latence, égalité gloutonne et conservation de distribution. Une vérification plus rapide ne prouve aucune des deux dernières propriétés.

## Vulkan, couverture et lacunes

```mermaid
flowchart TD
  A["Segment, forme et précision"] --> B{"Capacité déclarée et testée ?"}
  B -->|non| F["Autre variante ou bloc CPU"]
  B -->|oui| C{"Budget et transferts admissibles ?"}
  C -->|non| F
  C -->|oui| D["Comparer Vulkan et natif sur la même carte"]
  D --> E["Retenir le plan complet vérifié"]
  F --> E
```

| Besoin | Disponible dans Vulkan | Limite et réponse |
|---|---|---|
| Chevauchement | [Sémaphores à chronologie](https://docs.vulkan.org/samples/latest/samples/extensions/timeline_semaphore/README.html), commandes et barrières | `submitAndWait` est un choix de l’implémentation actuelle. Tester plusieurs commandes en vol avant de changer d’API. Deux files peuvent partager les mêmes unités matérielles. |
| Matrices spécialisées | [Cooperative matrices](https://docs.vulkan.org/refpages/latest/refpages/source/VK_KHR_cooperative_matrix.html) | Interroger les combinaisons de formes, types et accumulation. Une extension présente ne démontre ni l’efficacité à une colonne ni la prise en charge du bloc MXFP4 et de ses échelles. Conserver les shaders de dépaquetage. |
| Fidélité | [Contrôles flottants](https://docs.vulkan.org/refpages/latest/refpages/source/VK_KHR_shader_float_controls2.html) | Contrôler contraction et modes supportés. L’ordre de réduction, les fonctions transcendantes et la largeur des sous-groupes restent à tester. |
| Multi-GPU | [Accès pair par groupe et tas](https://docs.vulkan.org/spec/latest/chapters/memory.html) | Un ensemble de cartes visibles ne constitue pas nécessairement un groupe. Distinguer droits de copie et accès générique. Il faut encore programmer les collectives et le relais entre API. |
| macOS | [Sous-ensemble de portabilité](https://docs.vulkan.org/samples/latest/samples/extensions/portability/README.html) | Vérifier l’énumération et les fonctionnalités exposées par la couche de traduction. Mesurer Metal directement pour les opérations récentes et la pression mémoire. |

Vulkan garde deux rôles, couverture générale et témoin des optimisations communes. Les bibliothèques de produits, outils de capture et collectives propres à un fournisseur justifient un prototype natif lorsque la trace identifie le coût correspondant.

## Adaptateurs proposés

| Plateforme | Première implémentation | Expérience décisive et repli |
|---|---|---|
| macOS · Metal | Commandes par segment, [événements](https://developer.apple.com/documentation/metal/about-synchronization-events), [stockage partagé ou privé](https://developer.apple.com/documentation/metal/setting-resource-storage-modes). MSL pour poids compressés, route et GDP. | Sur Apple silicon comparer arène partagée et copie privée. Sonder les [opérations tensorielles Metal 4](https://developer.apple.com/documentation/metal/running-inline-ml-operations-in-a-shader-with-metal-4) pour le préremplissage. Garder un noyau MSL classique. |
| macOS · MLX au-dessus de Metal | Fournisseur facultatif de segments complets, initialement projections denses et vision sans état. [Mémoire unifiée](https://github.com/ml-explore/mlx/blob/main/docs/src/usage/unified_memory.rst). | Évaluer aux frontières, comptabiliser conversions et cache de l’allocateur. Ne partager une allocation Metal qu’avec propriété et synchronisation prouvées. Revenir à Metal si matérialisation des poids ou coupures fréquentes. |
| Linux et Windows · CUDA | Flux de copie et calcul, événements, produits groupés et [graphes CUDA](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html) par classe de formes. | Comparer rejeu et lancement classique avec routage variable. Tester [accès pair](https://docs.nvidia.com/cuda/cuda-driver-api/cuda-driver-api/group__CUDA__PEER__ACCESS.html) dans les deux sens sous chaque OS. Garder le relais hôte. |
| Linux · ROCm/HIP | Partager les tests et la description des tuiles avec CUDA. Sélectionner la taille de vague et les variantes par cible AMD. | Sur la R9700 si le runtime la prend en charge, comparer à RADV sur programme entier. Sonder [HIP pair à pair](https://rocm.docs.amd.com/projects/HIP/en/latest/reference/hip_runtime_api/modules/peer_to_peer_device_memory_access.html). Revenir à Vulkan si prise en charge insuffisante. |
| Linux · SYCL/oneAPI | Files et dépendances par événements, [USM](https://github.khronos.org/syclacademy/Lesson_Materials/Using_USM/) device pour le résident, copies explicites. | Comparer USM partagé et device, inclure migrations et erreurs asynchrones. Tester plusieurs largeurs de sous-groupe. Garder le produit portable si la spécialisation matricielle est absente. |
| Windows · D3D12 et DirectML | HLSL pour les formats spéciaux, barrières UAV et clôtures par file. [Liaisons DirectML](https://learn.microsoft.com/en-us/windows/ai/directml/dml-binding) pour segments denses compatibles. | [DirectML est en maintenance](https://learn.microsoft.com/en-us/windows/win32/direct3d12/dml-redirect). Isoler l’adaptateur et mesurer temporaires et persistants. Tester les [tas inter-adaptateurs](https://learn.microsoft.com/en-us/windows/win32/direct3d12/shared-heaps) avant partage. |
| Windows · WebGPU de repli | Prototype natif WGSL limité au dense, uniquement si couverture supplémentaire mesurée. | Lire les [limites de liaison et d’alignement](https://www.w3.org/TR/webgpu/), segmenter les arènes, vérifier les types disponibles et le coût de lecture asynchrone. Sans runtime validé, conserver Vulkan ou CPU. |

Le choix se fait au chargement sur la machine cible. Aucune hypothèse de passage gratuit entre MLX et Metal, entre DirectML et une autre API ou entre deux pilotes. Une nouvelle bibliothèque, y compris un runtime WebGPU, exige un ticket et une vérification de licence avant intégration.
