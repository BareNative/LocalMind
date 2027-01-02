# Les choix qui dépendent du matériel

Ce que LocalMind choisit selon la machine, comment, et ce qui ne l'est pas encore. La règle est dans l'[ADR 0170](../adr/0170-choisir-chaque-optimisation-selon-le-materiel.md). Une optimisation dont le gain dépend du matériel ajoute sa ligne ici.

## Mesurés au chargement

| Choix | API | Pour l'imposer | ADR |
|---|---|---|---|
| Nombre de jetons à partir duquel une tuile est utile | Vulkan | `LOCALMIND_TILES_FROM` | [0076](../adr/0076-prompts-vulkan-par-tuiles-a-ordre-garde.md) |
| Matrices coopératives, ou tuiles et produits jeton par jeton ; change les réponses, donc mesurées une fois par processus, et abandonnées seulement si elles sont une fois et demie plus lentes | Vulkan | `LOCALMIND_NO_COOPMAT` | [0128](../adr/0128-calculer-les-experts-d-un-prompt-par-les-matrices-cooperatives.md), [0182](../adr/0182-mesurer-les-matrices-cooperatives.md) |
| 16 ou 32 lignes par groupe dans les produits d'un prompt, avec la lecture par lignes de cache | Vulkan | `LOCALMIND_PRODUCT_ROWS` | [0162](../adr/0162-croiser-plusieurs-lignes-de-tuiles-dans-les-produits-d-un-prompt.md), [0163](../adr/0163-lire-les-poids-et-les-entrees-par-lignes-de-cache-entieres.md) |
| 32 ou 64 jetons par groupe dans ces mêmes produits | Vulkan | `LOCALMIND_PRODUCT_TOKENS` | [0127](../adr/0127-prendre-jusqu-a-128-jetons-par-groupe-dans-les-produits-du-prompt.md), [0196](../adr/0196-mesurer-combien-de-jetons-un-groupe-prend-ensemble.md) |
| Experts d'un prompt décodés ensemble ou un à la fois | Vulkan | `--paired-experts` | [0140](../adr/0140-decoder-les-poids-d-un-expert-deux-par-deux.md), [0164](../adr/0164-decoder-les-experts-d-un-prompt-par-quatre.md) |
| Experts absents de la carte : calculés par le processeur, ou lus par la carte dans l'arène ; par le processeur si le pilote ne peut pas donner toute l'arène, ou si plus de la moitié des experts ne sont dans aucune des deux mémoires et que le tampon des prompts peut servir | Vulkan, HIP, CUDA | `--missing-experts` | [0101](../adr/0101-calculer-les-experts-absents-sur-la-carte.md), [0205](../adr/0205-faire-passer-les-experts-d-un-prompt-par-un-tampon.md), [0208](../adr/0208-garder-l-arene-au-processeur-quand-peu-d-experts-sont-en-memoire.md) |
| Experts d'un prompt, quand l'arène n'est pas au pilote : calculés par la carte à travers un tampon, ou par le processeur | Vulkan, HIP, CUDA | `--missing-experts processor` pour le processeur | [0205](../adr/0205-faire-passer-les-experts-d-un-prompt-par-un-tampon.md) |
| Experts absents lus par la carte elle-même, ou copiés par des fils du processeur pendant qu'elle calcule | Vulkan | `LOCALMIND_COURIER` | [0174](../adr/0174-copier-les-experts-absents-pendant-que-la-carte-calcule.md) |
| Experts d'un prompt copiés d'avance par les files de la carte seules, ou pour moitié par des fils du processeur | Vulkan | `LOCALMIND_SHARE_COPIES` | [0220](../adr/0220-partager-les-copies-d-un-prompt-avec-le-processeur.md) |
| Attention éparse d'un prompt : nombre de jetons à partir duquel peser quatre têtes ensemble | Vulkan | `LOCALMIND_FOUR_HEADS_FROM` | [0166](../adr/0166-calculer-l-attention-eparse-par-quatre-tetes.md), [0171](../adr/0171-mesurer-a-partir-de-combien-de-jetons-peser-quatre-tetes.md) |
| Attention éparse d'un prompt : peu de registres, ou plus de lectures en attente à la fois | Vulkan | `LOCALMIND_FEW_REGISTERS` | [0193](../adr/0193-donner-un-pipeline-a-chaque-sous-passe-de-l-attention-creuse.md) |
| Récurrence des mixeurs GDP étalée sur les sous-groupes, ou une ligne par invocation ; change les réponses, donc mesurée une fois par processus, et seulement sans matrices coopératives | Vulkan | `LOCALMIND_WIDE_RECURRENCE` | [0179](../adr/0179-choisir-la-recurrence-etalee-sans-les-matrices-cooperatives.md) |
| Attention éparse d'un prompt : nombre de jetons à partir duquel noter les positions pour 64 jetons à la fois | Vulkan | `LOCALMIND_SHARED_KEYS_FROM` | [0177](../adr/0177-noter-les-positions-pour-64-jetons-a-la-fois.md) |

Ces mesures ont la même forme (`lm.trials`) : un tour pour réveiller la carte, puis les deux voies en alternance, le meilleur temps de chacune, jusqu'à trois tours d'accord à 5 % près, seize au plus. Chaque choix garde sa propre marge.

## Mesurés en répondant

| Choix | API | Pour l'imposer | ADR |
|---|---|---|---|
| Jetons d'un long prompt lus d'un trait pendant que d'autres réponses avancent : de 512 à 4 096, selon le temps du morceau précédent ; une coupe qui raccourcit peu l'attente est reprise | Vulkan | `LOCALMIND_PIECE_BESIDE` | [0199](../adr/0199-repondre-a-plusieurs-demandes-a-la-fois.md) |
| Répondre ensemble, ou l'une après l'autre, selon ce que coûte un jeton dans les deux cas | Vulkan | aucun moyen | [0199](../adr/0199-repondre-a-plusieurs-demandes-a-la-fois.md) |

## Constantes

Toutes viennent de la Radeon AI PRO R9700, sauf mention contraire.

| Choix | Valeur | Niveau visé | ADR |
|---|---|---|---|
| Part de la place donnée aux experts devinés | 2/5 | recherche automatique | [0168](../adr/0168-copier-les-experts-choisis-des-que-le-routeur-a-repondu.md) |
| Part d'un bloc copiée d'avance | 7/16, ou 13/16 avec les moteurs de copie ou l'aide du processeur ; [compte peu entre les deux](#la-part-dun-bloc-copiée-davance) | recherche automatique | [0125](../adr/0125-copier-d-avance-les-experts-probables-du-bloc-suivant.md), [0134](../adr/0134-copier-les-experts-par-les-moteurs-de-copie.md) |
| Experts du bloc suivant lus d'avance sur le disque pendant un prompt | un huitième des jetons pour commencer, puis selon la justesse des suppositions, de 4 à 128 ; `--no-prefetch` pour aucun | essai de la recherche automatique avec et sans | [0207](../adr/0207-lire-d-avance-sur-le-disque-les-experts-du-bloc-suivant.md) |
| Moteurs de copie que le pilote cache (RADV) | éteint ; `--copy-engines` les demande | mesuré par le banc d'essai à la demande, jamais retenu : c'est une fonction expérimentale du pilote | [0134](../adr/0134-copier-les-experts-par-les-moteurs-de-copie.md) |
| Part de ces places prise par un prompt, et experts admis après lui | racine carrée de ses jetons, jusqu'à la moitié ; un pour huit jetons, 256 au plus | recherche automatique | [0183](../adr/0183-donner-plus-de-place-aux-copies-des-prompts-courts.md) |
| Experts qu'un jeton peut faire entrer dans un cache plein | 24 ; 48 et 96 ne changent pas le débit | recherche automatique | aucune ; [mesures](routes.md#ce-que-le-meilleur-cache-aurait-manqué) |
| Files de copie employées à la fois | 2 | recherche automatique | [0125](../adr/0125-copier-d-avance-les-experts-probables-du-bloc-suivant.md) |
| Jetons d'un prompt lus ensemble | 4 096, réduits si la mémoire manque | recherche automatique (`promptChunk`) | [0155](../adr/0155-lire-les-longs-prompts-par-blocs-de-4096-jetons.md) |
| Copie des experts lus vers la mémoire du pilote sans passer par les caches du processeur | toujours, sur x86-64 ; `LOCALMIND_COPY_PAST_CACHE=0` la retire | au chargement | [0180](../adr/0180-remplir-l-arene-a-la-vitesse-de-la-memoire.md) |
| Remplissage des caches : attente avant le prompt, taille des lots | 6 s, 256 experts | plan, selon le débit du disque | [0169](../adr/0169-remplir-les-caches-pendant-les-premieres-requetes.md), [0184](../adr/0184-lire-d-abord-ce-que-les-passes-attendent.md) |

### La part d'un bloc copiée d'avance

Mesurée le 2 janvier 2027 sur la Radeon AI PRO R9700 : premier texte de trois prompts d'environ 11 000 jetons, neufs à chaque fois, les parts alternées sur un même serveur. Moyenne de trois lectures.

| Part | Moteurs de copie | Copies par des noyaux |
|---:|---:|---:|
| 3/16 | 6,44 s | 6,30 s |
| 7/16 | 5,32 s | **5,83 s** |
| 10/16 | 5,22 s | 5,92 s |
| 13/16 | **5,17 s** | 5,94 s |
| 16/16 | 5,19 s | 6,05 s |

Les deux valeurs retenues sont les meilleures, chacune pour sa voie. Prendre celle de l'autre coûterait 2 à 3 % ; une part trop petite coûte bien plus. Un choix mesuré sur la machine n'apporterait donc
presque rien ici. Il reste à faire ces mesures sur une carte au lien plus lent.

## D'après ce que le pilote déclare

| Choix | Ce qui décide | Pour l'imposer | Niveau visé | ADR |
|---|---|---|---|---|
| Positions de l'attention creuse gardées sur la carte | mémoire laissée aux experts | `--context` | aucun : la place prise se calcule | [0176](../adr/0176-garder-plus-de-positions-sur-la-carte.md) |
| Matrices BF16 du tronc arrondies sur six bits au lieu de huit | la carte a des matrices coopératives pour elles, ou CUDA la pilote | `--six-bit-trunk` ; change les réponses | aucun : une mesure ferait dépendre les réponses de la charge | [0175](../adr/0175-arrondir-sur-six-bits-par-defaut.md), [0204](../adr/0204-calculer-les-matrices-arrondies-par-cuda.md) |
| API qui pilote le GPU : Metal, CUDA ou Vulkan | Metal connaît la puce et ses noyaux la prennent en charge ; le pilote CUDA montre la carte et le plan n'y fait pas vérifier les jetons de la tête MTP | `--device-api` ; la recherche peut le changer | recherche automatique | [0192](../adr/0192-piloter-les-puces-apple-par-metal-par-defaut.md), [0206](../adr/0206-piloter-les-cartes-nvidia-par-cuda-par-defaut.md) |
| Scores lus après une passe : ceux des jetons possibles, ou tout le vocabulaire | Vulkan seulement ; la liste tient en 1 024 jetons et `min_p` la borne | aucun moyen pour l'utilisateur | aucune : la liste est toujours plus courte | [0187](../adr/0187-ne-lire-que-les-scores-des-jetons-possibles.md), [0195](../adr/0195-lire-tous-les-scores-sur-metal.md) |
| Lignes d'une matrice par groupe | fabricant et type de carte | `--rows-per-group` ; la recherche peut le changer | au chargement | [0075](../adr/0075-une-ligne-par-groupe-sur-les-cartes-amd-dediees.md) |

Le lancement groupé des pas des jetons ([ADR 0167](../adr/0167-lancer-ensemble-les-pas-des-jetons-d-un-prompt.md)) n'est pas un choix : il allège l'enregistrement par le processeur et ne change pas le calcul de la carte.

## CUDA, HIP, Metal et Direct3D 12

Ces quatre API passent par le même périphérique à flux. À part les experts absents sur HIP, rien n'y est chronométré au chargement : ce que le contexte déclare (`streams::Traits`) est employé partout où l'API tourne.

| Choix | API | Valeur | Mesurée sur | Pour l'imposer | Niveau visé | ADR |
|---|---|---|---|---|---|---|
| Lignes d'une matrice par groupe | CUDA | 1, fixée à la construction | RTX 4060 Ti ([mesures](cuda.md)) | aucun moyen | au chargement | [0077](../adr/0077-embarquer-les-noyaux-cuda-compiles.md) |
| | HIP | 1 pour RDNA 2, 3 et 4 | RDNA 4 seule ([mesures](hip.md)) ; supposée pour les autres | aucun moyen | au chargement | [0060](../adr/0060-ouvrir-le-runtime-hip-a-l-execution.md) |
| | Metal | 8 pour les matrices du tronc ; 32 pour les experts | Apple M2 pour le tronc ; non relevé pour les experts | aucun moyen | au chargement | [0072](../adr/0072-metal-par-le-peripherique-a-flux.md), [0194](../adr/0194-lire-huit-lignes-cote-a-cote-sur-metal.md) |
| | Direct3D 12 | 1, fixée à la construction | RTX 4060 Ti ([mesures](d3d12.md)) | aucun moyen | au chargement | [0098](../adr/0098-calculer-par-direct3d-12-avec-le-peripherique-a-flux.md) |
| Lecture commune des poids pour plusieurs jetons, dès deux jetons | CUDA, Direct3D 12 | tuiles de 8 lignes × 8 jetons | RTX 4060 Ti | aucun moyen | au chargement | [0077](../adr/0077-embarquer-les-noyaux-cuda-compiles.md), [0098](../adr/0098-calculer-par-direct3d-12-avec-le-peripherique-a-flux.md), [0204](../adr/0204-calculer-les-matrices-arrondies-par-cuda.md) |
| | Metal | tuiles de 8 lignes × 4 jetons ; au-delà de quatre jetons, 4 × 8 pour FP8, huit et six bits | Apple M2 | aucun moyen | au chargement | [0073](../adr/0073-prompts-metal-par-tuiles.md), [0194](../adr/0194-lire-huit-lignes-cote-a-cote-sur-metal.md) |
| | HIP | 1 ligne pour 8 jetons au plus | Radeon AI PRO R9700 | aucun moyen | au chargement | [0104](../adr/0104-lire-les-poids-une-fois-pour-plusieurs-vecteurs-sur-hip.md) |
| Experts d'un prompt calculés par groupes, ceux de l'hôte copiés dans un flux à part | HIP, CUDA | dès que la mémoire le permet | Radeon AI PRO R9700 | `LOCALMIND_NO_DRIVER_ARENA` ; `LOCALMIND_EXPERT_COPIES=serial` met les copies dans le flux des produits | au chargement | [0105](../adr/0105-calculer-les-experts-de-l-hote-par-groupes-sur-hip.md) |
| Suites de lancements rejouées par graphes | CUDA | à partir de 8 lancements | RTX 4060 Ti | `LOCALMIND_CUDA_GRAPHS=0` | au chargement | [0078](../adr/0078-rejouer-les-lancements-par-graphes-cuda.md) |
| Copie par un noyau plutôt que par le moteur de copie | les quatre | jusqu'à 2^18 flottants (1 Mio) | non relevé | aucun moyen | au chargement | aucune |

« Non relevé » : ni le code ni la documentation ne donnent de mesure pour cette valeur.

La taille des tuiles montre pourquoi une valeur ne vaut pas partout : 8 × 8 divise par deux à cinq le temps des deux grandes matrices BF16 sur la RTX 4060 Ti par CUDA, et multiplie celui de l'Apple M2 par trois à cinq ([ADR 0073](../adr/0073-prompts-metal-par-tuiles.md)).
