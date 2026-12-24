# Ce que le fork vLLM de Mistral 5 apporte au moteur

[Vue d’ensemble](README.md) · [État de l’art](etat-de-l-art.md) · [Protocole apparié](mesures.md) · Ticket chapeau [#305](https://github.com/BareNative/LocalMind/issues/305)

Étude du 22 décembre 2026. Le fork est `github.com/mistral/Mistral5-NemoChonk-Preview`, commit `16916ca`, celui des
[spécifications](../spec) ; LocalMind est lu sur `158ff91`. Les chemins du fork sont relatifs à sa racine, et `M5/` abrège
`vllm/models/mistral/mistral_large5/nvidia/`.

**Rien ici n'est mesuré.** Les seuls chiffres sont ceux des ADR du projet et ceux que le fork écrit dans ses commentaires, sur
d'autres cartes. Chaque proposition a son ticket et se décide par le [protocole apparié](mesures.md).

## Ce que le fork est, et n'est pas

| Constat | Conséquence |
|---|---|
| Mistral 5 n'a qu'un chemin NVIDIA (`M5/`). Ses noyaux lourds sont hors du dépôt : experts routés dans FlashInfer, GDP en décodage dans « Cake » et cuDNN, scores de l'indexeur dans DeepGEMM. | Ce qui se transpose est l'orchestration autour de ces noyaux, pas leur intérieur. |
| Le « décodage spécialisé » AMD (`mistral_large4/amd/specialized_decode`) sert Large 4 sur MI350 (CDNA4) : un noyau persistant par couche, dont les groupes de travail s'attendent les uns les autres en boucle active. | Non transposable : Vulkan ne garantit pas que tous les groupes d'un dispatch résident ensemble. Il n'y a pas de produit entier dans ce chemin. |
| Les noyaux RDNA (`csrc/rocm`, `csrc/attention/octave_rdna4`) sont génériques et ne servent pas Mistral. Aucun noyau MXFP4 ou W4A8 ne tourne sur RDNA 4 : ils exigent RDNA 3. | La feuille de route qui cite « les noyaux RDNA de l'implémentation de référence » vise des noyaux que la R9700 ne peut pas lancer. Leur façon de lire les poids, elle, se transpose. |
| La référence n'est pas stable au bit près entre ses propres chemins : le résiduel large diffère entre eager, Triton et CuTe (arrondi des coefficients d'écriture et de rétention, ordre de la lecture) ; la somme des dix experts se fait par additions atomiques. | Une égalité bit à bit n'a de sens que contre un chemin nommé. Le chemin eager est celui que `VLLM_BATCH_INVARIANT` choisit (`M5/wide_residual.py`). [Celui que suit chaque partie du moteur](../spec/chemin-suivi.md). |

## Où LocalMind fait plus de travail que le fork

```mermaid
flowchart LR
  subgraph Fork["Fork · un bloc en décodage"]
    direction TB
    f1["experts routés lancés avant le mixer"] --> f2["mixer : un produit q|k|v|porte"]
    f2 --> f3["un noyau : écriture des flux, lecture, norme, quantification"]
    f3 --> f4["experts partagés"]
    f4 --> f5["un noyau : somme routé + partagé, écriture, lectures du bloc suivant"]
  end
  subgraph LM["LocalMind · programme de jeton entier"]
    direction TB
    l1["lecture et norme (4 étapes)"] --> l2["mixer GDP : 14 étapes, 6 barrières"]
    l2 --> l3["routeur puis experts, après le mixer"]
    l3 --> l4["écriture, lecture, norme, FFN, écriture"]
  end
```

| Poste | Fork | LocalMind |
|---|---|---|
| Lecture des poids dans un produit | Une vague par rangée ; chaque voie charge 16 octets contigus à ceux de ses voisines ; échelle lue une fois par groupe de 32 ; boucle sans test (`csrc/rocm/skinny_gemms.cuh`, `mxfp4_w4a8_gemv_rdna3.cu`) | Chaque invocation lit 4 octets dans sa propre tranche de colonnes, soit 64 lectures espacées de 128 octets pour une rangée BF16 de 4 096 colonnes ; échelle relue à chaque mot ; `continue` sur un exposant nul ([matvec_bf16.comp](../../src/core/shaders/matvec_bf16.comp), [routed_expert.comp](../../src/core/shaders/routed_expert.comp)) |
| Mixer GDP en décodage | Cinq lancements : produit empilé, préparation (décroissance, bêta, convolution), récurrence, porte et norme, sortie (`M5/gdp.py`, `M5/gdp_decode_prep.py`) | Quatorze étapes, six barrières : six produits, trois arrondis BF16 séparés, convolution, récurrence, porte, sortie, arrondi ([appendMixer](../../src/core/EngineNemoChonk.cpp#L1755)) |
| Frontière de sous-couche | Un noyau pour la somme, l'écriture des trois flux, une ou deux lectures, la RMSNorm et la quantification ; le consommateur saute la sienne (`M5/wide_residual.py`) | `writeStreams`, `mixStreams`, `rmsNorm` en deux passes, `fakeQuantFp8`, `add` |
| Routage | Avant le mixer, puisque les experts ne lisent que l'entrée du bloc (`M5/routed_moe_overlap.py`) | Avant le mixer, dans le chemin par sous-couche (ADR 0015) comme dans le programme de jeton entier (ADR 0080) |
| Prompt sur la carte | Un produit pour tous les jetons ; récurrence bouclée dans le noyau | Un produit pour tous les jetons là où la carte y gagne (ADR 0076) ; trois étapes de récurrence par jeton ; un bloc routé en une soumission (ADR 0091) |
| Jetons refusés (MTP) | Un emplacement d'état par jeton de la fenêtre ; annuler, c'est lire un autre indice (`M5/gdp.py`) | Copie de l'état de chaque mixer après chaque jeton, restauration au refus (ADR 0009) |
| Cache d'attention | Clés, valeurs et échelles d'une position contiguës (528 octets) ; échelles sorties du produit ; top-k par histogramme | Tableaux séparés ; toutes les clés de l'indexeur décodées à chaque jeton au-delà de `dsa.topk` ; `nth_element` |

L'ADR 0036 compte 61 ms pour un jeton entier sur la R9700, dont 22 pour les mixers GDP, 16 pour les experts routés et 14 pour
les experts partagés : presque tout est du produit matriciel. Les six projections d'un mixer lisent environ 114 Mo de poids
BF16, soit 3,9 Go par jeton pour les 32 mixers. C'est un calcul sur les formes, pas une mesure : il dit que le mixer est
probablement borné par la lecture des poids, donc que la première ligne du tableau pèse plus que le nombre d'étapes.

## Propositions de performance

Classées par rapport entre gain attendu et risque. « Égalité » dit ce que la proposition change aux bits : ceux du chemin
processeur, la référence (ADR 0004), ou ceux de la carte, comparés à lui par tolérance (ADR 0018).

| # | Proposition | Gain attendu | Égalité | Ticket |
|---|---|---|---|---|
| 1 | Lire les poids d'un produit par blocs de 16 octets entrelacés entre les invocations, l'échelle une fois par groupe, sans branche dans la boucle | Le plus probable, sur tous les produits de la carte | Les bits de la carte changent (autre partage des colonnes entre partiels) ; `matvec_bf16` et `matvec_fp8` changent ensemble | [#306](https://github.com/BareNative/LocalMind/issues/306) |
| 2 | Arrondi BF16 et requantification dans l'épilogue des produits ; six projections d'un mixer en une plage de rangées ; une étape par frontière de sous-couche | Moyen : moins d'étapes et de barrières | Aucun changement si chaque rangée garde son ordre d'accumulation | [#307](https://github.com/BareNative/LocalMind/issues/307) |
| 3 | Router avant le mixer dans le programme de jeton entier ; reprendre après un expert manquant sans refaire le routage | Sûr quand la carte ne garde qu'une partie des experts ; incertain sinon | Aucun changement | [#308](https://github.com/BareNative/LocalMind/issues/308) |
| 4 | Prompt sur la carte : poids lus une fois par lot, récurrence GDP bouclée dans le shader, routage par lot | Fort, sur la lecture du prompt seulement | Aucun changement ; une variante à matrices coopératives serait comparée par tolérance | [#309](https://github.com/BareNative/LocalMind/issues/309) |
| 5 | Un état GDP par jeton de la passe ; passes du drafter dans un programme ; tête calculée seulement si la proposition précédente est acceptée | Faible en régime normal, fort quand le journal passe par l'hôte | Aucun changement | [#310](https://github.com/BareNative/LocalMind/issues/310) |
| 6 | Ligne de cache d'une position d'un seul tenant ; indexeur noté sur les codes ; top-k par histogramme | Croît avec le contexte, au-delà de 2 048 positions | Aucun changement pour le top-k ; à vérifier pour l'indexeur (sous-normaux) | [#311](https://github.com/BareNative/LocalMind/issues/311) |
| 7 | Processeur : poids W4A8 non signés avec correction par la somme des activations ; activation par table ; une quantification par latent ; produits à plusieurs vecteurs pour BF16 et FP8 | Faible à moyen | Aucun changement | [#312](https://github.com/BareNative/LocalMind/issues/312) |

### Trois précisions

**La proposition 1 n'est aucun des deux essais déjà perdus.** L'ADR 0016 a changé l'arithmétique (produits entiers), l'ADR 0036
le nombre de groupes de travail (1, 4 ou 8 rangées par groupe). Ici le produit et les groupes restent, seule change l'adresse
que lit chaque invocation. Le fork donne 32 µs pour un produit 4 bits de 4 096 par 4 096 sur une 7900 XTX
(`csrc/rocm/q_gemm_rdna3.cu`), soit environ 260 Go/s de poids, contre environ 160 Go/s pour les produits du tronc sur la R9700 :
deux cartes et deux formats, donc un ordre de grandeur, pas une promesse.

**Pour une passe de vérification de deux jetons, le fork n'a pas de réponse.** Ses notes disent que son produit étroit coûte à
peu près une lecture des poids par vecteur (`vllm/model_executor/layers/utils.py`), et il ne change de noyau qu'à partir de
cinq vecteurs. L'essai du shader à quatre vecteurs (ADR 0010) concorde avec lui. Le seuil de l'ADR 0036, une passe de deux à
moins de 1,5 jeton, ne peut donc venir que des propositions 2 et 5.

**Le recouvrement n'est pas acquis.** Le fork garde le sien désactivé par défaut (`VLLM_MISTRAL_ROUTED_MOE_OVERLAP`), à cause
d'un blocage sous contention, et borne la part de la carte laissée aux experts par des tables réglées par forme. Le gain sûr de
la proposition 3 est qu'un expert manquant est connu avant le mixer, pendant lequel le processeur peut le calculer.

## Propositions d'architecture

| Proposition | Ce que fait le fork | Ticket |
|---|---|---|
| **Décrire une sous-couche une fois.** Chacune existe en trois formes dans le moteur (jeton, lot, programme), les experts en quatre, et la boucle du résiduel est écrite quatre fois. | Les blocs sont câblés à la construction : un bloc tient les lectures du suivant, et une lecture est une description (lecture des flux, norme, consommateur, vecteur normé gardé ou non) dont le noyau déduit ce qu'il fait (`M5/model.py`, `M5/wide_residual.py`). C'est aussi l'endroit où brancher les segments de l'ADR 0052, que le moteur n'utilise pas encore. | [#313](https://github.com/BareNative/LocalMind/issues/313) |
| **Séparer les réglages libres d'un shader de son arithmétique.** Le découpage en 64 invocations fixe l'ordre des sommes partielles : la géométrie fait partie du contrat. | Tables JSON par forme et par carte, avec repli (`M5/cute_dsl_moe_configs`). Tout paramètre d'un noyau spécialisé doit entrer dans la clé de son cache, faute de quoi chaque appelant reçoit la première compilation (`specialized_decode/mono/common/plan/build_key.py`). | [#314](https://github.com/BareNative/LocalMind/issues/314) |
| **Mesurer les noyaux avec des poids hors du cache, et nommer le chemin de référence.** | Le banc du fork efface un grand tampon entre deux répétitions, parce qu'en rejeu les poids restent dans le cache de la carte, ce qui flatte certains pavages (`benchmarks/kernels/benchmark_rdna_hybrid_w4a16_gemm.py`). Les essais perdus restent en commentaire à côté du code, avec leurs chiffres. | [#315](https://github.com/BareNative/LocalMind/issues/315) |

## Ce qu'il ne faut pas reprendre

- Le noyau persistant à boîtes aux lettres et à attentes actives : il suppose des groupes co-résidents et des lectures relues en boucle.
- Les flux latéraux, les priorités de flux et les « green contexts » : propres à CUDA.
- La somme des experts par additions atomiques : son ordre n'est pas déterminé.
- Le préremplissage GDP en forme WY (`third_party/flash_linear_attention/ops/chunk.py`) : jamais égal au bit près, et l'état dépendrait de la découpe du prompt.
- La pagination du cache d'attention, le complément des têtes de l'indexeur à 32, le softmax en ligne en base 2.
- Les `rsqrt`, `rcp` et `exp2` matériels approchés du noyau CDNA.
- Le regroupement des experts identiques : le fork le mesure plus lent de 7,5 %.

## Limites de cette étude

- Aucun code n'a été exécuté, ni celui du fork ni celui de LocalMind.
- Les noyaux externes (FlashInfer, cuDNN, DeepGEMM, FlashMLA) n'ont pas été lus dans la version que le fork utilise.
- Plusieurs grands fichiers RDNA n'ont été lus qu'en partie (`skinny_gemms.cuh`, `q_gemm_rdna3_wmma.cu`, `octave_rdna4/decode.hip`), et `csrc/gdn/fused_gdn_decode_kernel.cu` pas du tout.
- Le découpage en vagues que RADV applique à un groupe de 64 invocations n'est pas vérifié, ni la taille du cache de la R9700.
- La présence de couches sparse qui réutilisent la sélection de la précédente dans Nano n'a pas pu être établie : `params.json` n'est pas dans le dépôt du fork.
