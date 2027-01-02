# Architecture de LocalMind

Pour les évolutions proposées, voir [Inférence locale sur plusieurs accélérateurs](inference/README.md) et l’[ADR 0037](adr/0037-plan-execution.md).

## Organisation

```
src/core/            le cœur, en modules C++23 (aucun en-tête propre ; les en-têtes tiers restent dans les fragments globaux)
  Json.cppm            lm.json       valeur, analyseur et écriture JSON
  Util.cppm            lm.util       fichiers, processus, chemins
  Trials.cppm          lm.trials     deux voies chronométrées l'une contre l'autre au chargement, pour les choix selon le matériel (ADR 0170)
  Settings.cppm        lm.settings   chaque réglage de vitesse et de mémoire, déclaré une fois (ADR 0028)
  Image.cppm           lm.image      images PNG et JPEG décodées comme PIL (ADR 0022)
    ImagePng.cpp, ImageJpeg.cpp        les décodeurs, sans dépendance
    ImagePrepare.cpp                   grille de tokens, redimensionnement et normalisation de mistral-common
  Vision.cppm          lm.vision     tour vision de Mistral 5 : encodeur Pixtral, fusion de patchs, adaptateur (référence CPU ; produits et attention sur GPU)
  Hardware.cppm        lm.hw         inventaire, télémétrie, sondes de débit
    HardwareProbe.cpp                  procfs/sysfs (Linux), API système (Windows, macOS)
    Devices.cpp                        catalogue des accélérateurs et des domaines mémoire (ADR 0044)
    Links.cpp                          liens orientés entre domaines mémoire (ADR 0047)
    HardwareBench.cpp                  débits mémoire et SSD
    Gpu.cpp                            Vulkan : adaptateurs, budget mémoire, débit hôte <-> GPU
    UploadRoutes.cpp                   mesure des voies de l'arène de l'hôte vers la carte : transit, pages verrouillées ou importées
  Streams.cppm         lm.streams    ce que le calcul demande à une API à flux, à événements et à adresses : le contexte que HIP, Metal, CUDA et Direct3D 12 fournissent
  Hip.cppm             lm.hip        cartes AMD vues par HIP, cibles pour lesquelles les noyaux sont compilés (ADR 0060)
    HipRuntime.cpp                     le runtime HIP, ouvert à l'exécution
    HipContext.cpp                     une carte : mémoire, flux, événements, noyaux de hip/*.hip compilés par hiprtc
  Cuda.cppm            lm.cuda       cartes NVIDIA vues par CUDA, et ce que le pilote dit de chaque paire (ADR 0077)
    CudaRuntime.cpp                    le pilote CUDA, ouvert à l'exécution
    CudaContext.cpp                    une carte : mémoire, flux, événements, noyaux de hip/*.hip et cuda/*.cu
    CudaCopies.cpp                     copies entre deux cartes, directes et par l'hôte, vérifiées et chronométrées
    cuda/CudaKernels.cpp               outil de construction : compile ces noyaux par nvrtc, une fois par génération de cartes
  D3D12.cppm           lm.d3d12      cartes vues par Direct3D 12 sous Windows, leurs budgets mémoire et ce qui leur manque (ADR 0098)
    D3D12Runtime.cpp                   DXGI et Direct3D 12, ouverts à l'exécution
    D3D12Context.cpp                   une carte comme flux : mémoire, files de calcul, clôtures, barrières
    d3d12/*.hlsl                       ses noyaux, compilés en DXIL à la construction
  Metal.cppm           lm.metal      GPU des puces Apple vus par Metal, ce que LocalMind leur demande (ADR 0072)
    MetalContext.cpp                   un GPU : mémoire, files, événements, noyaux de metal/*.metal compilés par Metal
  Layout.cppm          lm.layout     tailles vérifiées, tranches, fenêtres de fichier et plans des matrices de poids (ADR 0042)
  Scratch.cppm         lm.scratch   tampons temporaires d'une session : arène bornée, réutilisée, avec son pic et son remplissage
  Segment.cppm         lm.segment   segments : plages lues et écrites, ordre qu'elles imposent, choix du backend (ADR 0052)
  Execution.cppm       lm.execution tickets par file, allocations possédées, dépendances, annulation et perte de carte (ADR 0053)
  Session.cppm         lm.session   emplacements à génération et état d'une session, publié quand chaque propriétaire a fini (ADR 0054)
  DirectIo.cppm        lm.io         lectures qui contournent le cache de pages, mémoire alignée
  Reads.cppm           lm.reads      voie de lecture de l'arène : contrat soumission/complétion, réserve de fils en lectures directes (ADR 0048)
  ReadsUring.cppm      lm.reads.uring  voie io_uring avec O_DIRECT, pour le banc (ADR 0049)
  ReadsSystem.cppm     lm.reads.system  ports de complétion (Windows), dispatch_io et F_RDADVISE (macOS), pour le banc
  ExpertStore.cppm     lm.experts    arène RAM des experts routés, remplie par une voie de lecture (ADR 0013), dans la mémoire du pilote si elle convient (ADR 0100), SSD tenu éveillé sous Linux (ADR 0027)
  ReadBench.cppm       lm.readbench  rejoue les lectures d'experts par chaque voie et compare les octets (--read-benchmark)
  ReadCaps.cppm        lm.readcaps   ce qu'un fichier de poids et son volume offrent aux lectures (--read-capability)
  ReadSchedule.cppm    lm.readsched  ce qu'un autre ordonnancement aurait fait d'une course enregistrée (--schedule-routes)
  Profile.cppm         lm.profile    profil d'usage des experts, gardé d'une session à l'autre (ADR 0014)
  Gguf.cppm            lm.gguf       conteneur GGUF : métadonnées et table des tenseurs, lus des premiers octets (ADR 0019)
  Timeline.cppm        lm.timeline   spans d'une génération tracée : segments, files, domaines mémoire, attentes exposées (ADR 0039)
  ExpertCache.cppm     lm.expertcache politique du cache d'experts de la carte et choix de l'emplacement cédé dans l'arène
  Routes.cppm          lm.routes     routes d'experts enregistrées, et leur rejeu contre la politique de cache (ADR 0040)
  Insight.cppm/.cpp    lm.insight    ce que le modèle calcule, gardé pour une vue : normes du résiduel et experts choisis (ADR 0086), états cachés tant qu'une vue les demande (ADR 0095)
  Benchmark.cppm       lm.bench      mesure des configurations de réglages : vitesses, mémoire, divergences (ADR 0029)
  Paired.cppm          lm.paired    rapports par paire, intervalle et verdict d'une comparaison A/B (docs/inference/mesures.md)
  Quality.cppm         lm.quality    ce que deux configurations calculent sur les mêmes jetons d'un travail figé, contre des marges (docs/inference/qualite.md, ADR 0103)
  Optimise.cppm        lm.optimise  recherche des réglages les plus rapides, un à la fois ; quand un choix mesuré s'applique (ADR 0032)
  Score.cppm           lm.score     score d'une machine avec un modèle, et meilleures configurations d'une recherche (ADR 0201)
  Suggest.cppm         lm.suggest   modèles proposés au téléchargement, classés pour la machine (ADR 0202)
  BenchmarkRecords.cppm lm.records   résultats gardés par modèle, avec ce sur quoi ils ont été mesurés ; ce qui est périmé
  Model.cppm           lm.model      dépôts : fichiers, en-têtes safetensors, architecture, classes de poids
  Hub.cppm             lm.hub        Hugging Face : recherche, inspection distante, téléchargements
  Planner.cppm         lm.plan       placement VRAM / RAM / SSD
  Tokenizer.cppm       lm.tokenizer  Tekken et SentencePiece, formats de conversation v3 à v15
  Kernels.cppm         lm.kernels    formats BF16 / FP8 E4M3 / MXFP4 et produits associés (AVX2)
    KernelsGguf.cpp                    produits des poids GGUF Q8_0, Q6_K, Q4_K : blocs décodés en flottants, seize voies (ADR 0030)
    KernelsAttention.cpp               attention creuse : scores et sélection de l'indexeur, têtes calculées ensemble par tuiles du cache (ADR 0071)
  OpenAi.cppm          lm.openai     protocole OpenAI : requête, réponse, flux de chunks, raisonnement séparé
  Trace.cppm           lm.trace      suivi d'une génération : phases, chiffres, appels d'outils, historique des requêtes (événements pour l'interface)
  Tools.cppm           lm.tools      outils intégrés (date, lecture d'un dossier) et appels en attente d'approbation (ADR 0012)
  Engine.cppm          lm.engine     interface du moteur
    EngineNemoChonk.cpp                Mistral 5 : passage avant, cache d'experts
    EngineDense.cpp                    Mistral denses (7B, Nemo, Small, Ministral, Ministral 3) et Mistral Small 4 : décodeur, dispositions Mistral et Hugging Face
    EngineMock.cpp                     moteur scripté (vrai tokenizer, réponses fixes) pour les tests
  Compute.cppm         lm.compute    périphérique de calcul GPU
    ComputeVulkan.cpp                  Vulkan : arènes de poids, produits, programmes d'étapes enchaînées (ADR 0018), experts
    ComputeStreams.cpp                 les mêmes opérations sur des flux (lm.streams) : HIP, Metal, CUDA et Direct3D 12, par des noyaux qui suivent les shaders
    shaders/*.comp                     noyaux GLSL, compilés en SPIR-V par glslc et embarqués ; coopmat_*.comp seulement si glslc connaît BF16 et E4M3 (ADR 0099)
src/app/
  Api.hpp / Api.cpp    façade : la seule unité qui importe les modules et que du code à en-têtes peut appeler
  Main.cpp             WebFront : fenêtre native ou serveur seul ; ligne de commande
ui/                  interface (HTML, CSS, JavaScript sans dépendance), embarquée dans l'exécutable
  benchmark.js         lancement du benchmark, avancement, graphiques de comparaison et effet de chaque réglage seul (ADR 0034)
  settings.js          panneau des réglages : chacun sur la partie de la machine qu'il touche, automatique ou à la main (ADR 0033)
  lab.js, lab.css      mode banc d'essai, sur lequel l'application s'ouvre sans option : machine dessinée, essais en direct, score, podium, modèles conseillés (ADR 0203)
  parts.js, emblems.js (et .css)  dessins des composants et des boîtiers ; médailles des technologies et des réglages
  machine.js, icons.svg  vue illustrée de la machine : composants, bus, chiffres en direct (les illustrations servent aussi aux panneaux)
  panels.js              panneaux de suivi d'une requête (raisonnement, moteur, outils), détachables dans leur fenêtre
  model.js               panneau « Modèle » : experts employés par chaque token, couche par couche, et norme de chaque flux du résiduel (ADR 0094)
  latent.js              espace latent dans ce panneau : nuage des tokens et lecture par la tête après chaque couche (ADR 0095)
  windows.js             ouverture d'un panneau dans sa propre fenêtre : par WebFront dans la fenêtre native, par le navigateur ailleurs
  attachments.js         images jointes au message : sélecteur, glisser-déposer, collage, vignettes
tests/               tests unitaires
tools/gen_unicode.py génère la table des catégories Unicode du tokenizer
tools/gen_gguf_reference.py   un petit GGUF écrit par la bibliothèque de llama.cpp, référence de tests/data/gguf
tools/gen_image_reference.py les images de référence de tests/data/image et les empreintes de leurs pixels
tools/gen_vision_reference.py la tour vision minuscule de tests/data/vision, calculée par les classes de la référence
```

WebFront est une bibliothèque d'en-têtes qui ne doit pas être analysée comme module par GCC 16 : `Main.cpp` ne voit que
`Api.hpp`, et tout y circule sous forme de texte JSON. L'API HTTP compatible OpenAI passe par une route de WebFront
(`/v1/`, `Main.cpp`) : la requête est remise à `api::handleHttp`, qui répond sur un fil à elle, et le serveur tire les morceaux
de la réponse un à un, ce qui fait partir un flux d'événements au rythme du modèle ; un client qui s'en va arrête la génération. L'API vérifie
elle-même ce que le serveur ne sait pas : l'en-tête `Origin` (identique à `Host`), `Host` sur la machine locale (contre le
DNS rebinding) et le jeton `Bearer` (comparé en temps constant) dès que le serveur écoute au-delà de la machine locale. Les appels de l'interface sont asynchrones : une seule fonction
exposée, `lm.call(id, méthode, arguments)`, dont le résultat revient comme événement ; les services ne s'exécutent
jamais sur le fil du serveur. La télémétrie est diffusée deux fois par seconde.

**Outils.** Quand l'interface propose les outils intégrés (`--tools-dir`), les appels du modèle attendent dans les services
(`lm.tools`) : la page ne fait que désigner un appel à exécuter ou à refuser, et le résultat est diffusé à toutes les
fenêtres. La conversation reprend d'elle-même quand chaque appel de la réponse a le sien (ADR 0012).

## Ce que la machine sait faire

Le placement part de mesures, pas de fiches techniques :

- **lien PCIe** : le saut le plus étroit entre le GPU et le processeur (une carte graphique se trouve derrière le
  commutateur de sa propre carte) ; on retient la capacité du lien, car un GPU au repos redescend à 2,5 GT/s ;
  sous Windows, le lien vient de l'arbre des périphériques, où le port racine ne déclare rien : pour NVIDIA, `nvidia-smi`
  donne le maximum du slot ; pour les autres cartes, la capacité affichée est celle de la carte, qui peut dépasser le slot ;
- **débit hôte → GPU** : copie de 256 Mio par Vulkan, meilleure de quatre ;
- **mémoire** : copie sur un cœur et sur tous les cœurs ;
- **SSD** : lecture directe (cache disque contourné) d'un fichier de poids, séquentielle puis huit lecteurs
  parallèles par blocs de la taille d'un expert, la charge réelle du niveau SSD ;
- **calcul des experts** : les produits flottants du moteur sur des poids de la taille d'un expert, quatre experts à la
  fois sur tous les threads : c'est ce que coûte un expert absent de la VRAM, bien en dessous du débit de la mémoire
  (ADR 0024).

Chaque sonde garde la meilleure passe : une perturbation ne peut que ralentir une copie.

## Mistral 5 Nano

Lu dans le checkpoint (60 861 tenseurs) :

| Classe | Taille | Lecture |
| --- | --- | --- |
| Experts routés : 28 couches × 512, MXFP4, 3,3 Mio chacun | 44,6 Gio | 10 par couche et par token |
| Tronc : 32 mixers GDP, 8 attentions sparse, experts partagés, routeurs | 6,5 Gio | à chaque token |
| Tête de sortie | 1,5 Gio | à chaque token |
| Table d'embeddings | 1,5 Gio | une ligne par token |
| Encodeur vision | 3,1 Gio | seulement avec une image, depuis la RAM |
| Tête de prédiction multi-tokens (MTP) | 1,7 Gio | facultative |

Trois propriétés du modèle servent le placement :

1. chaque token ne lit que 280 experts sur 14 336 : le tronc tient dans 16 Go de VRAM et les experts se répartissent
   par fréquence d'usage ;
2. le routeur et les experts routés lisent l'entrée du bloc, **avant** le mixer (« shortcut MoE ») : les experts d'une
   couche sont connus pendant que son attention calcule, ce qui laisse le temps de les amener ;
3. les matrices accompagnées d'échelles sont des poids latents : le modèle s'exécute avec leur arrondi FP8 (un octet
   par poids), moitié moins lourd en VRAM que le BF16 stocké.

### Placement

Ordre de remplissage : tête, tronc et état d'attention sur le niveau le plus rapide ; table d'embeddings en RAM ;
puis les experts, les plus sollicités d'abord, en VRAM, en RAM, enfin sur le SSD. En mémoire
unifiée, l'arène des experts lus sur le SSD garde 1 Gio avant le cache du GPU, et un tronc trop grand va sur le GPU
autant qu'il y tient (ADR 0027). Un expert absent de la VRAM est
calculé sur place par le CPU, au débit mesuré pour ses produits, ou par une carte dédiée qui le lit dans une arène de la
mémoire vive, demandée quand le lien est plus rapide et qu'un quart de la mémoire disponible reste libre (ADR 0114). La tête MTP n'est chargée que là où
elle accélère : calcul sur CPU et tous les experts en mémoire avec elle (ADR 0010), ou carte dédiée qui les lit tous dans cette arène, avec Vulkan (ADR 0122). Sur une machine à mémoire unifiée, VRAM et RAM puisent dans le même budget.

La vitesse annoncée est une estimation : octets de poids lus par token sur chaque niveau, divisés par le débit du
niveau. La part des lectures servie par les experts en cache suit une loi tirée des mesures de Strata sur un modèle de
même forme (512 experts, 10 par token) ; elle sera remplacée par le profil d'usage que le moteur enregistre.

### Moteur

`EngineNemoChonk.cpp` suit l'implémentation de référence de Mistral point par point (voir `docs/spec`) : résiduel large à
trois flux, GDP (mémoire associative par tête, trois écritures par token), attention sparse sans encodage de position
avec indexeur, MoE latent, et l'émulation du FP8 de l'entraînement (activations par blocs de 32, cache d'attention,
indexeur). Les matrices accompagnées d'échelles sont arrondies en FP8 au chargement et gardées sur un octet par poids et un
octet d'échelle pour 32 (ADR 0017), sur le CPU comme sur le GPU. Il génère un token à la fois, ou,
avec le drafter, juge en une passe jusqu'à quatre tokens : le dernier retenu et trois proposés (`Sampling.cpp` pour
l'acceptation, ADR 0009 pour le retour en arrière). À côté d'un GPU qui ne garde qu'une partie des experts, la passe
tient dans un programme si la carte lit les autres dans l'arène (ADR 0110), et seules les propositions probables y sont
jugées (ADR 0111) ; sinon, une seule proposition, et la passe va couche par couche (ADR 0025). Sous Vulkan, les étapes
d'un jeton généré vont par vagues, et le programme du jeton suivant s'enregistre pendant le calcul (ADR 0112).

Le cache des couches d'attention sparse est stocké en FP8 comme pendant l'entraînement : un octet par valeur et un octet
d'échelle (puissance de 2) par demi-vecteur de clé ou de valeur et par clé d'indexeur, soit 645 octets par token et par
couche (5 Gio pour les huit couches à 1 M tokens, contre 20 Gio en flottants 32 bits). Relu, une ligne vaut exactement
ce que `fakeQuantFp8` en fait ; sans l'émulation de l'entraînement (`--full-precision`) le cache est en BF16. Jusqu'à
`dsa.topk` (2 048) tokens l'indexeur n'intervient pas : chaque position est lue. Au-delà il note toutes les clés
(somme sur ses 4 têtes de ReLU du produit requête-clé) et retient les 2 048 meilleures, des positions déjà écrites
seulement, donc causales ; les tests le vérifient (`indexerSelect`, sélection de taille `topk`, croissante, sans doublon)
et la course longue (`LOCALMIND_TEST_MODEL`, voir plus bas) compte les sélections non conformes (`selectionFaults`).

**Sur le CPU seul**, tout se calcule avec les noyaux AVX2 de `lm.kernels` ; les fichiers de poids sont projetés en
mémoire, le cache disque du système tenant lieu de niveau RAM. C'est la référence à laquelle le moteur GPU est comparé
(tests unitaires des produits et des experts, sorties identiques en génération gloutonne pour le tronc).

**Experts entiers (W4A8).** Sur demande (`--int8-experts`), les experts routés sont calculés avec des produits entiers : poids
E2M1 doublés en int8, activations quantifiées en int8 par groupes de 32, chaque groupe réduit par des produits scalaires
entiers (ADR 0016), avec les instructions que le processeur a (AVX2, AVX-512 VNNI, NEON). Les sorties diffèrent de celles du chemin flottant, qui reste la référence et le réglage par défaut. Avec
un GPU dont le pilote expose ces produits, un second shader les calcule sur la carte ; sinon tout reste en flottants.

**Avec un GPU**, l'orchestration reste sur le CPU et les calculs lourds passent par `lm.compute` :

- le tronc et la tête sont copiés en VRAM dans des arènes de 1 Gio ; chaque sous-couche regroupe ses produits dans une
  seule soumission (six pour un mixer GDP), entrées et sorties dans des tampons que le GPU projette, sans commande
  de copie ;
- le reste de la VRAM devient le **cache d'experts**, dimensionné en octets. Il démarre vide et se remplit à la
  demande : aucun temps de chargement, et il contient ce que la conversation utilise. S'il peut contenir tous les
  experts, ils y sont copiés au chargement et le CPU n'en calcule plus aucun. Les experts présents sont
  évalués sur le GPU (deux produits MXFP4, activation et arrondi FP8 en trois étapes d'une même soumission) pendant
  que le CPU calcule sur place ceux qui manquent ;
- un expert manquant prend un emplacement libre, sinon celui d'un expert moins sollicité (le moins utilisé parmi
  huit tirés au hasard), dans la limite de 24 remplacements par token pour qu'un changement de sujet ne sature pas
  le lien PCIe ;
- quand l'arène des experts est dans la mémoire du pilote (ADR 0100, ADR 0114), la carte peut calculer elle-même les
  experts absents en les lisant par le lien : le programme du jeton ne s'arrête plus pour eux. Le chargement mesure si c'est
  plus rapide que le processeur (`missingExperts`, ADR 0101). Les experts admis échangent alors leur place avec les évincés,
  une fois le jeton calculé ;
- quand cette arène peut tenir tous les experts, le noyau garde dans la carte ceux qu'il vient d'y lire : les admettre n'est
  plus qu'une copie interne, et l'usage récent des jetons générés pèse davantage dans le choix (ADR 0113).

**D'un tour à l'autre**, l'état de la conversation est conservé : seul ce que le nouveau prompt ajoute est calculé. Les
caches d'attention se coupent à n'importe quelle position, mais les mémoires GDP, récurrentes, ne reviennent pas en
arrière ; or le format de conversation retire le raisonnement de l'historique. Le moteur garde donc une copie de ces
mémoires (environ 30 Mio) prise juste avant le dernier token du prompt. Si le nouveau prompt prolonge tout ce qui a été
lu, la lecture continue ; s'il s'en écarte après la copie, elle reprend de la copie ; sinon elle repart de zéro.

**Prompt par lots.** Le prompt se lit par blocs de 32 tokens (le dernier token reste seul, pour ses logits), couche par
couche : les projections de chaque couche sont des produits de tous les tokens du bloc (les poids ne sont lus qu'une fois,
`matmulBf16`), la récurrence GDP et l'attention sparse causale (écriture dans le cache, sélection de l'indexeur) restent
token après token à l'intérieur de la couche, et les experts routés sont traités expert par expert : chacun est décodé une
fois pour tous les tokens du bloc qui l'ont choisi (`matmulMxfp4`). Chaque token reçoit exactement ce que lui donne la
lecture token par token (mêmes opérations dans le même ordre : tests bit à bit sur les noyaux, mêmes ids générés sur le
vrai modèle). Mesuré sur CPU, prompt de 81 tokens : 21,6 s token par token, 5,5 s par blocs (3,9 fois plus vite). Sur
GPU, une couche d'experts envoie son bloc en trois soumissions (routeur, experts présents sur la carte, projection de
sortie), et le processeur calcule les experts absents pendant la deuxième (ADR 0091) ; les remplacements du cache d'experts
restent décidés token par token. Les produits du tronc lisent les poids une fois pour le bloc là où la carte y gagne
(ADR 0076). Quand la carte lit elle-même l'arène (ADR 0101), les blocs passent à 2 048 tokens (ADR 0109), le dernier prenant avec lui un petit reste (ADR 0133) : elle calcule alors tous les
experts, chacun une fois pour les tokens qui l'ont choisi, les absents passant par une petite zone de transit, et le cache
d'experts ne change qu'une fois par prompt (ADR 0102). Le tronc avance par 256 tokens au plus à l'intérieur d'un bloc, moins si la carte est petite. Les flux
résiduels y restent alors sur la carte du premier bloc du modèle au dernier, et l'hôte ne fait que choisir les experts (ADR 0123). Ce qui suit les experts d'un bloc est enregistré
pendant que la carte calcule la suite du bloc précédent (ADR 0124 et 0137). Sur une carte dédiée qui a d'autres files de calcul, les experts que
le bloc suivant demandera probablement y sont copiés pendant ce temps (ADR 0125), par les moteurs de copie si le pilote les montre (ADR 0134), sinon pour moitié par deux fils du processeur là où c'est plus rapide (ADR 0220), dans une place que le cache reprend entre deux prompts (ADR 0135) ; elle calcule ceux de son cache sans
attendre la fin de ces copies (ADR 0126). Les produits du tronc prennent jusqu'à 128 tokens par groupe de travail (ADR 0127), et les experts se calculent eux aussi par les matrices coopératives (ADR 0128). Le dernier programme du prompt écrit aussi le cache d'attention du drafter (ADR 0131).

**Préfixes gardés.** Ce que toutes les conversations d'un client ont en commun (prompt système, outils, réglages : tout ce
qui précède le premier `[INST]`) est conservé à part, avec les mémoires GDP et les caches d'attention, pour quatre
préfixes au plus (le moins récemment utilisé part). Un prompt qui commence par l'un d'eux repart de là, même si l'état
courant suit une autre conversation. `reset()` les oublie.

**Images.** Le tokenizer écrit une image comme sa grille de jetons `[IMG]` ; le moteur remplace chacun, dans le prompt, par un id
au-delà du vocabulaire qui désigne une place d'une image (`vision::Gallery`, ADR 0023). La reprise de la conversation et les
préfixes gardés comparent ces ids : deux images ne se confondent pas, et une image déjà vue n'est pas réencodée. La tour vision
n'est lue qu'au premier prompt qui montre une image. Ses poids restent en mémoire : avec un GPU, ses produits et son attention
y sont calculés, les poids passant par un tampon fixe (ADR 0026), soit environ 12 s pour une image de 1024 × 768 sur une Radeon
AI PRO R9700 ; sans GPU, le CPU la calcule, en deux minutes et demie environ sur un Ryzen 9 3900X.

**Plusieurs conversations.** Le moteur de Mistral 5 peut en tenir quatre, dont une en service (`openConversation`, `useConversation`, `closeConversation`, ADR 0197).
Leurs états prennent des places déjà réservées : une conversation seule les garde toutes. Une passe peut porter des jetons de chacune (`forwardTogether`, ADR 0198).
Un seul fil, `serveLoop` dans `Api.cpp`, tient le moteur et répond aux demandes : `Engine::serve` les prend à un comptoir (`Desk`), plusieurs à la fois quand la carte le permet,
et lit un long prompt par morceaux entre lesquels les autres réponses continuent (ADR 0199). Ce qui veut le moteur pour soi, comme un chargement, passe par `EngineAlone`.

Limites actuelles : images pour Mistral 5 seulement.

Où part le temps avec le GPU (Radeon AI PRO R9700, par token) : experts routés 28 ms, mixers GDP 20 ms, experts
partagés et FFN 15 ms, tête 8 ms, attention sparse 4 ms. Les produits du tronc lisent environ 160 Go/s de poids.

## Mistral denses

`EngineDense.cpp` lit les deux dispositions d'un même modèle : celle de Mistral (`params.json`,
`consolidated.safetensors`) et celle de Hugging Face (`config.json`, `model.layers.*`). Elles diffèrent par les noms des
tenseurs et par l'ordre des lignes de `wq` et `wk`, donc par la paire de composantes que la RoPE fait tourner. Une couche
est une attention causale à requêtes groupées (avec la fenêtre glissante des modèles qui en ont une) puis une SwiGLU,
chacune précédée d'une RMSNorm. Les poids sont lus en BF16 (ou en blocs GGUF, voir plus bas) dans les fichiers projetés en mémoire, les calculs sont en
FP32, et le cache d'attention est en BF16 (FP32 avec `trainedQuantization` désactivé). Il garde toutes les positions,
y compris celles qu'une fenêtre glissante ne lit plus : la reprise d'une conversation le coupe à n'importe laquelle. Un prompt se lit par blocs de 32
tokens. La référence est `MistralForCausalLM` (`MinistralForCausalLM` pour la fenêtre glissante) de `transformers` :
`tools/gen_dense_reference.py` écrit de petits checkpoints aléatoires dans les deux dispositions, avec leurs logits
(`tests/data/dense`), que les tests comparent à ceux du moteur.

**Ministral 3.** Dans la disposition Mistral, le moteur lit aussi des poids FP8 à une échelle par matrice, avec des activations arrondies en FP8, une RoPE
étendue par YaRN et des requêtes qui grandissent avec la position (`llama_4_scaling`). La référence est `Ministral3ForCausalLM` (ADR 0087).

**Mistral Small 4.** Le même moteur lit l'attention latente et les experts routés de Small 4 (ADR 0096). Les clés et les valeurs d'une position viennent d'un vecteur de 256
composantes, commun aux têtes : le cache garde ce vecteur, tel que les produits le lisent, avec les 64 composantes de clé que la RoPE tourne, soit 768 octets par position et par couche. La partie
routée est la somme de 4 experts sur 128, ajoutée à celle d'un expert partagé. La carte reçoit d'abord la tête et les couches sans leurs experts, puis des experts tant qu'il
reste de la place, dans l'ordre du profil d'usage ; ils n'en bougent plus. Les autres sont lus par le processeur dans les fichiers projetés. La référence est `Mistral4ForCausalLM`, sauf pour le facteur que YaRN donne aux scores de l'attention : il suit `apply_scale` (ADR 0097).

**Fichiers GGUF.** Un répertoire qui ne contient qu'un fichier GGUF d'architecture `llama` (celle des Mistral denses dans
llama.cpp) se lit comme les deux autres dispositions : `inspectDirectory` lit l'en-tête du fichier (`lm.gguf`), donne aux
tenseurs les noms de la disposition Mistral (`blk.3.attn_q.weight` devient `layers.3.attention.wq.weight`, et les lignes de
`wq` et `wk` y sont déjà dans l'ordre entrelacé de la RoPE) et tire les paramètres des métadonnées (`llama.block_count`,
`llama.attention.head_count`, …) ; un `params.json` ou `config.json` à côté, celui du dépôt d'origine, ajoute les fenêtres
d'attention (`sliding_window`), que llama.cpp n'écrit pas. Les matrices sont en Q8_0, Q6_K ou Q4_K, les gains en FP32 ; tout
autre format, une RoPE étendue ou qui ne tourne qu'une partie des têtes, une autre architecture, un fichier découpé en
plusieurs parties : le modèle est listé avec la raison (`supportNote`) et ne se charge pas. Le tokenizer reste lu dans le
`tekken.json` ou le `tokenizer.model.v3` du répertoire (ADR 0019). Les produits sont ceux de `matmulQuant` (ADR 0030) : le
moteur donne, sur les poids déquantifiés, les logits du moteur BF16 à l'ordre des sommes près
(`tests/GgufEngineTests.cpp`, avec `tests/TinyDense.hpp` qui écrit le même petit modèle dans les deux formes).

Avec un GPU, les matrices restent en blocs dans la mémoire de la carte (`Device::addMatrixBlocks`, un shader par format :
`matvec_q8_0.comp`, `matvec_q6_k.comp`, `matvec_q4_k.comp`) : un fichier Q4_K_M y tient en un peu plus du quart de ce que
prendraient les mêmes poids en BF16. Chaque invocation calcule une rangée et lit les octets de ses blocs par leur mot (un bloc
Q8_0 fait 34 octets : il ne commence pas toujours sur un mot) ; les sommes sont dans un autre ordre que ceux du processeur,
donc les produits sont proches, non identiques (`tests/GgufEngineTests.cpp`, le même texte glouton).

**Télécharger un GGUF.** Un dépôt de fichiers GGUF contient plusieurs quantifications du même modèle : on en désigne une par
`propriétaire/dépôt:quantification` (`bartowski/Mistral-7B-Instruct-v0.3-GGUF:Q4_K_M`). Le hub liste les fichiers, lit l'en-tête
du fichier choisi par requêtes partielles (la table des tenseurs s'affiche avant le téléchargement), et télécharge dans
`propriétaire--dépôt--quantification` le fichier, plus le tokenizer et la configuration du modèle d'origine, que le dépôt de
quantifications n'a pas (ADR 0031). L'interface propose les quantifications d'un dépôt qui en a plusieurs.

Avec un GPU, la tête de sortie puis autant de couches entières que le budget de VRAM en contient y sont copiées : leurs
produits matriciels y sont calculés, le reste (normes, RoPE, attention et son cache) reste sur le CPU. Les produits du
périphérique n'additionnent pas dans le même ordre que les noyaux du CPU : les logits sont proches, pas identiques au bit
près, et les tests exigent le même texte glouton.

## Feuille de route

1. **Experts** : profil d'usage persistant pour préremplir le cache, lecture directe du SSD pour les machines dont la
   RAM ne contient pas tous les experts, préchargement pendant l'attention grâce au shortcut MoE, noyaux entiers W4A8
   (codes E2M1 doublés en int8, activations int8) comme les noyaux RDNA de l'implémentation de référence.
2. **Tronc** : fusion des étapes d'une sous-couche sur le GPU pour réduire les allers-retours, noyaux mieux adaptés à
   chaque architecture de GPU.
3. **Prédiction multi-tokens sur GPU** : à mesurer sur une machine dont la carte garde tous les experts, et à porter aux
   autres API que Vulkan (ADR 0122).
4. **Anciens modèles Mistral** (denses) pour les petites configurations ; image ; API compatible OpenAI.
5. Validation sous Windows (RTX 4060 Ti 16 Go) et macOS (M2 16 Go, MoltenVK), puis Strix Halo.
