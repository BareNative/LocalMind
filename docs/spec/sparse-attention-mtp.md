# Spec exacte : attention sparse MQA, indexer, MXFP8, MTP — Mistral 5 Nano

Source de vérité : `vllm/models/mistral/` du dépôt `github.com/mistral/Mistral5-NemoChonk-Preview`, commit `16916ca8d880553d3fa46e40715654c1b6d2f2c3` (noté `M/`), plus fichiers
du même commit extraits par `git show` (notés `vllm/...`). Abréviations de fichiers :

| Abrév. | Fichier |
|---|---|
| `SMQA` | `M/mistral_large5/nvidia/sparse_mqa.py` |
| `TRI` | `M/mistral_large5/nvidia/sparse_mqa_triton.py` |
| `FP8C` | `M/mistral_large5/nvidia/sparse_mqa_fp8_cache.py` |
| `IDX` | `M/mistral_large5/nvidia/indexer.py` (**c'est celui-ci qui sert pour ML5**, pas `M/nvidia/indexer.py` qui est l'indexer ML4/MLA avec RoPE/SSMax) |
| `MTP` | `M/mistral_large5/nvidia/mtp.py` |
| `MODEL` | `M/mistral_large5/nvidia/model.py` |
| `SCL` | `M/mistral_large5/nvidia/fp8_scales.py` |
| `SAI` | `vllm/model_executor/layers/sparse_attn_indexer.py` |
| `CFG` | `vllm/transformers_utils/configs/mistral.py` |
| `CPUL` | `csrc/cpu/sgl-kernels/paged_mqa_logits.cpp` |
| `TOPK` | `csrc/.../top_k_per_row.cu`, `vllm/model_executor/layers/indexer_topk.py` |

Notation : `T` = nombre de tokens de la séquence (positions 0..T-1), `x[t]` vecteur ligne.
Tous les `Linear` sont **sans biais** : `y = x @ W.T` avec `W` de forme (out, in).
« bf16(.) » = arrondi au plus proche pair vers bfloat16 ; le modèle de référence tourne en
bf16 avec accumulations fp32 dans les noyaux.

---------------------------------------------------------------------------------------------

## B. Attention sparse « MQA » (couches `*`)

### B.0 Résumé (branche Nano)

* 16 têtes de requête × 256, **1** tête K et **1** tête V de dim 256 partagées par les 16 têtes
  (`SMQA:456-457` impose `num_kv_heads == 1`, `SMQA:463` impose `head_size == 256`).
* **Aucun encodage de position** : ni RoPE ni biais positionnel sur q/k/v. La classe est
  documentée « (NoPE) » (`SMQA:719`), `forward` (`SMQA:796-813`) ne reçoit même pas `positions`,
  et le drafter fait `del positions` (`MTP:280`). `rope_theta=10000` de params.json est **inutilisé**
  pour ces couches (`nope:"nope"`). L'ordre n'intervient que via le masque causal et les mixers GDP.
* Échelle : `scale = head_dim**-0.5 = 256**-0.5 = 1/16` (`SMQA:757`, passée à `Attention` `SMQA:783`,
  puis au noyau `SMQA:617`).
* Pas d'ALiBi, pas de fenêtre glissante, pas de soft-cap, pas d'« attention sink »
  (`SMQA:446-451`, `TRI:754`).
* Softmax **uniquement** sur l'ensemble `S(t)` renvoyé par l'indexer (≤ 2048 positions, toutes ≤ t).
* Si `t+1 <= 2048` : `S(t) = {0..t}` ⇒ **attention causale dense complète exacte** (voir C.5).

### B.1 Entrées de la couche

Appel tronc (`MODEL:530`) : `self_attn(linear_input, normed_hidden_states=normed)`.

* `normed` = lecture du résiduel large **après RMSNorm `attention_norm`** de la sous-couche
  (`MODEL:476-491` ; `block_input[0] = (normed, linear_input)`), `linear_input` = le même tenseur,
  éventuellement déjà pré-quantifié MXFP8 (`QuantizedActivation`) pour la projection qkv.
* Donc **q, k, v ET l'indexer lisent la même entrée normalisée `xn = attention_norm(lecture du résiduel)`**
  (`SMQA:801-810` : `indexer_input = normed_hidden_states if not None else hidden_states`).

Appel MTP (`MTP:179`) : `self_attn(normed_attn)` — idem, `xn = attention_norm(x)`.

### B.2 Projections q, k, v (`SMQA:740-749, 801-802`)

`qkv_proj` = concaténation verticale `[wq ; wk ; wv]` (mapping `MODEL:1165-1190`, `MTP:405-417`,
`packed_modules_mapping = {"qkv_proj": ["wq","wk","wv"]}` `MTP:306-309`) : une seule GEMM de sortie
4096+256+256 = 4608, découpée `split([4096, 256, 256])`.

```python
# xn : (T, 3072)   — entrée normalisée (cf. B.1)
# Linéaires MXFP8 (cf. section E) : Lin(W, x) = quantification dynamique de x puis GEMM fp8.
Q = Lin(wq, xn)            # (T, 4096)
K = Lin(wk, xn)            # (T, 256)
V = Lin(wv, xn)            # (T, 256)
Q = bf16(Q).reshape(T, 16, 256)     # tête h = colonnes [256*h : 256*(h+1)]  (Attention.forward: view(-1, num_heads, head_size))
K = bf16(K)                          # (T, 256)   1 tête KV
V = bf16(V)                          # (T, 256)
```

Remarque : les trois partagent la **même** activation quantifiée (un seul quant de `xn`, blocs de 32
sur les 3072 colonnes d'entrée → identique que l'on fasse 1 ou 3 GEMM).

### B.3 Écriture du cache KV

`forward_includes_kv_cache_update = False` (`SMQA:176`) : `Attention.forward` appelle d'abord
`do_kv_cache_update` (écrit K[t], V[t] de **tous** les tokens du pas courant) puis le noyau
d'attention. Donc le token t voit sa propre clé/valeur (auto-attention incluse).

* Nano : `fp8_kv_cache:true` ⇒ `cache_dtype` « auto » devient `"fp8_ds_mla"`
  (`vllm/model_executor/models/config.py:2123-2128`) ⇒ `write_fp8_rows` (`SMQA:539-547`) :
  K et V sont **quantifiés fp8 avant d'être relus**, y compris pour le token courant. Voir section D.
* Sinon (bf16) : stockés tels quels (`SMQA:548-558`).

On note `K~[j]`, `V~[j]` les valeurs **relues** du cache (déquantifiées, section D).

### B.4 Sélection des positions

L'indexer (section C), appelé **avant** l'attention (`SMQA:803-811`), écrit pour chaque token
requête `t` une ligne `topk[t, 0:2048]` d'indices **relatifs à la requête** (positions 0..t),
complétée par `-1`. Le noyau masque tout indice `< 0` ou hors cache
(`TRI:100`: `mask_kv = mask_n & (indices >= 0) & (indices < seq_kv)`), et s'arrête à
`valid_counts[t]` (`TRI:253-255`, `SMQA:596-617`).

### B.5 Calcul (noyau bf16 `TRI:62-120, 222-300` ; noyau fp8 `TRI:124-215, 398-482`)

Mathématiquement, pour chaque token `t` et tête `h` :

```python
S = [j for j in topk[t] if j >= 0]            # |S| = min(t+1, 2048), tous j <= t
logit[j] = (Q[t,h] · K~[j]) * (1/16)           # j in S ;  · = produit scalaire sur 256 dims
p = softmax(logit over S)                      # masque causal = appartenance à S, rien d'autre
O[t,h] = sum_{j in S} p[j] * V~[j]             # (256,)
# si S vide (jamais en mono-séquence car t ∈ S) : O = 0  (TRI:277-283)
```

Le « masque causal » n'est **pas** appliqué par le noyau d'attention : il est entièrement porté
par l'indexer, qui ne score que les clés `[0, t]` (C.4). Il n'y a pas de masque additif.

Détails numériques exacts du noyau (utiles seulement pour le bit-à-bit ; un softmax fp32 est
équivalent à ~1e-3 relatif près) :

```python
# base 2 : sm_scale_log2 = (1/16) * log2(e)              (TRI:823)
# par tuiles de 64 indices dans l'ORDRE de topk[t]         (TRI:96, _BLOCK_N=64)
qk   = fp32( dot(Q_bf16, K_bf16) ) * sm_scale_log2        # dot accumulé en fp32 (TRI:108)
emax'= max(emax, max(qk))                                 # online softmax (TRI:40-58)
p    = exp2(qk - emax')                                   # fp32
esum = esum * exp2(emax - emax') + sum(p)                 # fp32, p NON arrondi
acc  = acc  * exp2(emax - emax') + dot( bf16(p), V_bf16 ) # !! p arrondi en bf16 avant le dot (TRI:118)
O    = bf16( acc / esum )                                 # (TRI:281-283)
```

* Variante fp8 (décodage, `TRI:195-213`) : `qk = (dot(Q[:128], k0)*sk0 + dot(Q[128:], k1)*sk1) * sm_scale_log2`
  où `k0,k1` sont les valeurs e4m3 brutes (exactes en bf16) et `sk*` les échelles 2^e ; puis
  `acc_g += dot( bf16(p * sv_g), v_g )` pour g ∈ {0,1} (moitiés 0:128 et 128:256 de V).
  C'est algébriquement identique à utiliser `K~ = k*sk`, `V~ = v*sv` (échelles puissance de 2 ⇒ exact),
  à l'arrondi bf16 de `p*sv` près.
* Variante « split-K » (`TRI:303-392, 585-671`) : les 2048 indices sont coupés en 1..16 tranches
  traitées séparément puis fusionnées par log-sum-exp (`_choose_num_kv_splits` `TRI:715-735`).
  Résultat mathématiquement identique ; ordre de sommation différent.
* En préfill avec cache fp8, les lignes sont d'abord déquantifiées en bf16 (`bf16(val*scale)`, exact)
  dans un workspace puis le noyau bf16 est utilisé (`SMQA:630-643`, `TRI:674-712`).

### B.6 Projection de sortie (`SMQA:759-767, 811-813`)

```python
A = O.reshape(T, 4096)            # concat des 16 têtes dans l'ordre h=0..15 (Attention: output.view(-1, 16*256))
Y = Lin(wo, A)                    # (T, 3072) ; wo : (3072, 4096), MXFP8 (qscale (3072,128)) ; activation A quantifiée (E)
```

`Y` est la sortie du mixer. Tronc : écrite dans le résiduel large via `attention_wide_residual`
(`MODEL:532-537`, hors périmètre). MTP : `MTP:179-180` (section F).

### B.7 Séquence de moins de 2048 tokens

Pour un token à la position `t` avec `t+1 <= 2048` l'indexer renvoie **toutes** les positions `0..t`
dans l'ordre croissant puis des `-1` (`top_k_per_row.cu:369-389` : « Shortcut if the length of the row
is smaller than Top-K » ; noyau fusionné : « Rows that see at most K keys get them all, in order »,
`fused_mqa_topk.cu:264-267`). ⇒ **attention causale dense standard** (softmax sur 0..t), le score
de l'indexer n'a alors AUCUNE influence sur le résultat. Le scoring de l'indexer n'est jamais
sauté dans ML5 (le raccourci `should_skip_indexer_scoring` `SAI:595-611` ne concerne que la route
« DENSE_MHA » de sparse-MLA, inexistante pour `SparseMQAMetadata`), mais ses **clés doivent quand
même être calculées et mises en cache** pour les tokens futurs (position ≥ 2048).

Conséquence d'implémentation : tant que `T <= 2048`, on peut ne pas calculer `wq_b`/scores ;
il faut seulement stocker les clés d'indexer (128 dims/tok/couche) si la séquence peut dépasser 2048.

---------------------------------------------------------------------------------------------

## C. Indexer (« lightning indexer » DSA) — `IDX:570-704`

### C.0 Paramètres Nano

`n_heads = 4`, `head_dim = 128`, `topk = 2048`, `eps = dsa.norm_eps = 1e-6` (`CFG:604`, `IDX:606`),
`is_fp8 = True` (`fp8_indexer`), **pas de RoPE, pas de SSMax** (`IDX:571` « NoPE, no SSMax » ;
`rope_head_dim:0`, `ssmax_scaling:false`).
`weights_scale = head_dim**-0.5 * n_heads**-0.5 = 128**-0.5 * 4**-0.5 = 1/(2*sqrt(128)) ≈ 0.0441942`
(`IDX:625`).
Planchers d'amax : `q_amax_floor = k_amax_floor = 0.0` pour Nano — attention : le défaut Python est
1e-10 (`IDX:55-56, 592-605`) mais `CFG:610-615` écrit toujours l'attribut avec
`float(dsa.get(...) or 0.0)`, donc absent de params.json ⇒ **0.0**.

Tenseurs : `q_input_norm.{weight,bias}` (3072), `wq_b.weight` (512,3072) **MXFP8** (qscale (512,96),
`quantize_indexer_q_projection:true` ⇒ non exclu, `CFG:328-329`), `wk.weight` (128,3072) **bf16 pur**,
`weights_proj.weight` (4,3072) **bf16 pur** (`wk_weights_proj` construit avec `quant_config=None`,
`IDX:616-623`), `k_norm.{weight,bias}` (128).

### C.1 Entrée

`x = xn` = **la même entrée normalisée (`attention_norm`) que qkv** (B.1). L'indexer applique
par-dessus sa propre LayerNorm côté requête seulement.

### C.2 Côté requête (`IDX:658-660`)

```python
# q_input_norm : vraie LayerNorm (centrée par la moyenne) AVEC poids ET biais, eps=1e-6
#   (vllm LayerNorm, layernorm.py:218-265 → F.layer_norm ; variance biaisée /N)
mu  = mean(x, axis=-1, keepdims=True)
var = mean((x-mu)**2, axis=-1, keepdims=True)
q_in = (x - mu) / sqrt(var + 1e-6) * q_input_norm.weight + q_input_norm.bias     # (T, 3072), calcul bf16 (poids bf16)
q  = Lin(wq_b, q_in)                       # (T, 512)  MXFP8 : q_in quantifié dynamiquement (section E)
q  = bf16(q).reshape(T, 4, 128)            # tête h = colonnes [128*h : 128*(h+1)]
```

### C.3 Côté clé et poids de têtes (`IDX:661-662, 673-685`)

```python
# une seule GEMM bf16 NON quantifiée : W = [wk ; weights_proj]  (132, 3072), entrée = x (PAS q_in)
kw = bf16( x @ concat([wk, weights_proj]).T )     # (T, 132)
k_raw = kw[:, :128]                                # (T, 128)
w     = kw[:, 128:132]                             # (T, 4)   poids par tête, dépend du token REQUÊTE

# k_norm : LayerNorm avec poids et biais, eps = 1e-6, calculée en fp32 (IDX:340-345)
mean = sum(k_raw)/128 ; var = sum((k_raw-mean)**2)/128
k = (k_raw - mean) * rsqrt(var + 1e-6) * k_norm.weight + k_norm.bias
k = fp32(bf16(k))                                  # !! arrondi bf16 AVANT la quantification fp8 (IDX:345)
```

Note : les clés sont calculées à partir du `x` de **leur propre** token (position j) et mises en
cache ; `w` et `q` sont ceux du token requête t.

### C.4 Quantification fp8 (fp8_indexer:true) — `IDX:92-105, 140-155, 276-296`

Fonction d'échelle commune (puissance de 2 **arrondie vers le haut**) :

```python
def pow2_scale(amax, floor=0.0, fp8_max=448.0):
    amax  = max(amax, floor)                  # fp32
    s     = fp32(amax / 448.0)
    bits  = (as_uint32(s) + 0x007FFFFF) & 0x7F800000     # efface la mantisse en arrondissant l'exposant vers le haut
    scale = as_float32(bits)                  # = 2**ceil(log2(s)) ; = s si s est déjà une puissance de 2 ; 0 si s == 0
    inv   = 0.0 if scale == 0 else 1.0/scale
    return scale, inv

def to_e4m3(v):      # conversion fp32 → float8 e4m3 (OCP "fn" : pas d'inf), arrondi au plus proche pair
    return round_to_nearest_even_e4m3(clamp(v, -448.0, 448.0))
```

Clé (une échelle par token, bloc = les 128 dims) :
```python
ks[j], inv = pow2_scale(max(abs(k[j])))
k8[j] = to_e4m3(k[j] * inv)                   # (128,) ; valeur déquantifiée = k8[j] * ks[j]
# stockage : 128 octets + 1 float32 d'échelle (ou 4 octets UE8M0 identiques sur SM100, IDX:294-296) — équivalent
```

Requête (une échelle par (token, tête)) et repli des échelles dans les poids (`IDX:144-155`) :
```python
qs[t,h], inv = pow2_scale(max(abs(q[t,h])))
q8[t,h] = to_e4m3(q[t,h] * inv)               # (128,)
wgt[t,h] = fp32(w[t,h]) * qs[t,h] * weights_scale          # fp32 ; ordre : (w * q_scale) * weights_scale
```
(Sur GPU avec DeepGEMM, les têtes sont complétées de 4 à 32 avec q8=0, wgt=0 — sans effet, `IDX:82-89,156-159`.)

Effet numérique : `amax/scale ∈ (224, 448]` ; e4m3 n'a que 3 bits de mantisse ⇒ erreur d'arrondi
relative ≤ 2^-4 (6,25 %) par composante normale, ≈ 2–4 % RMS ; les composantes telles que
`|v|/scale < 2^-6` tombent dans les sous-normaux (pas absolu 2^-9·scale) et celles `< 2^-10·scale`
s'annulent. **Cela ne change que le CHOIX des 2048 positions** (classement près du seuil), jamais
directement les valeurs d'attention ; et rien du tout si `t+1 <= 2048`.

### C.5 Score et top-k

Score de la clé `j` pour la requête `t` (`CPUL:117-126`, même formule que DeepGEMM `fp8_mqa_logits`) :

```python
I[t, j] = ks[j] * sum_{h=0..3} wgt[t,h] * max(0, sum_{d} fp(q8[t,h,d]) * fp(k8[j,d]))
        # ≡ sum_h  w[t,h] * (1/sqrt(128)) * (1/sqrt(4)) * ReLU( q~[t,h] · k~[j] )
        #   avec q~ = q8*qs, k~ = k8*ks (valeurs déquantifiées)   — ReLU par tête AVANT pondération ;
        #   w[t,h] peut être négatif (aucune activation sur weights_proj).
# accumulation fp32 (bf16 sur SM100/Blackwell par défaut : config.py:74-84, deep_gemm.py:695-739 —
# différence visible seulement sur les ex æquo proches du seuil)
```

Domaine causal : clés `j ∈ [0, t]` (t inclus ; la clé du token courant est écrite dans le cache avant
le scoring, `IDX:674-683`). En préfill `cu_seqlen_ks[t]=début de requête`, `cu_seqlen_ke[t]=t+1`
(`SAI:912-913,1024-1033` ; construction `vllm/v1/attention/backends/mla/indexer.py:509-530` : `ke = ks + position + 1`) ; en décodage `seq_len` = longueur du contexte incluant le token
(`SAI:1237-1247`, `top_k_per_row.cu:585-587`).

Top-k (`SAI:1075-1081, 1292-1299`) :

```python
n = t + 1
if n <= 2048:
    topk[t] = [0, 1, ..., n-1] + [-1]*(2048-n)      # TOUT, ordre croissant, sans tri (top_k_per_row.cu:369-389)
else:
    topk[t] = les 2048 indices j de plus grand I[t,j]   # ORDRE NON SPÉCIFIÉ (non trié)
```

* **Ex æquo** : non déterministe dans la référence. Sélection radix par histogrammes sur les bits
  fp32 ; les éléments du bin seuil partageant les 32 mêmes bits sont émis par `atomicAdd` dans
  l'ordre d'arrivée des threads (`top_k_per_row.cu:271-286`) ; le noyau fusionné est « exact up to
  ties » et classe même des codes fp24 (8 bits de mantisse bas ignorés) sur son chemin rapide
  (`fused_mqa_topk.cu:267-269`). La référence de debug est `torch.topk` (`indexer_topk.py:618-630`).
  ⇒ Pour une réimplémentation : n'importe quel départage est conforme ; recommandé = plus petit
  indice d'abord (ou `std::nth_element` sur (score desc, index asc)).
* L'ordre des indices dans `topk[t]` n'affecte que l'ordre de sommation du softmax (B.5).
* Scores = `-inf`/NaN : impossible avec des entrées finies (échelle 0 ⇒ score 0).

### C.6 Version « pleine précision » acceptable ?

Remplacer q8/k8 par q/k bf16 (pas de fp8) donne les mêmes scores à ~3 % près ⇒ ensembles top-k
qui diffèrent seulement autour du rang 2048 quand `t >= 2048`. Le modèle a été entraîné avec
l'indexer fp8 ; pour reproduire la référence il faut l'émuler (coût négligeable : ~10 lignes).
Recommandation : implémenter C.4 exactement (c'est bon marché) ; ne rien calculer si `T <= 2048`.


---------------------------------------------------------------------------------------------

## E. Quantification « MXFP8 » des projections linéaires (W8A8, blocs de 32)

### E.1 Quels linéaires sont MXFP8 ? Règle pratique

Le config devient `quant_method: modelopt / quant_algo: MXFP8` avec
`exclude_modules = ["*lm_head", "*output"]` (`CFG:319-339` ; `wq_b` de l'indexer n'est PAS exclu car
`quantize_indexer_q_projection:true`, `CFG:328-329`). Puis `SCL:42-116` inspecte les noms de tenseurs
du checkpoint et **ajoute aux exclusions** les modules sans `qscale_weight` :

* tous les `self_attn.*` des blocs `linear_attention` (mixers GDP) si `attention.wo_gate`,
  `attention.w_beta`, `attention.w_decay` n'ont pas d'échelle (`SCL:26, 159-168`) ;
* `*routed_expert_down_proj`, `*routed_expert_up_proj` (MoE latent) si sans échelle (`SCL:27, 170-171`) ;
  même traitement pour le drafter (`SCL:119-156`, appelé `MTP:337-341`) ;
* tout-ou-rien par famille : un mélange lève `ValueError` (`SCL:192-197`).
* Construits explicitement sans quantification : `indexer.wk` + `indexer.weights_proj`
  (`quant_config=None`, `IDX:616-623`), `lm_head` (`MTP:361-366`), embeddings, normes.

**Règle pour la réimplémentation** (chargeur `prepare_ml5_weights`, `MODEL:910-1031`) :

| Checkpoint | Exécution de référence |
|---|---|
| `X.weight` (BF16) **+ `X.qscale_weight`** et module non exclu | **MXFP8 W8A8** : poids → e4m3 + E8M0 au chargement (`MODEL:946-951, 968-972`), activation d'entrée quantifiée dynamiquement à chaque appel |
| `X.weight` (BF16) **sans** `qscale_weight` | **BF16 pur** : `y = bf16(x_bf16 @ W_bf16.T)` (accumulation fp32), aucune quantification d'activation (`MODEL:988-1019`, `yield` tel quel) |
| module exclu mais `qscale_weight` présent | l'échelle est **ignorée**, poids BF16 utilisé tel quel (`MODEL:991-993, 1016-1018`) |
| module cible MXFP8 sans `qscale_weight` | erreur d'assertion au chargement (`MODEL:1023-1025`) — n'arrive pas grâce à `SCL` |
| `*.qscale_act` | toujours ignoré (`MODEL:944-945, 989-990`) : l'activation est dynamique (`qdynamic_act:true`) |

Les clés `quantize_attn_projections`, `quantize_kv_a` de params.json ne sont lues nulle part dans les
fichiers consultés : c'est la présence de `qscale_weight` qui fait foi. Pour la couche sparse :
`wq, wk, wv, wo, indexer.wq_b` = MXFP8 ; `indexer.wk`, `indexer.weights_proj` = BF16.
(MoE `experts.N` / `shared_experts` / `gate` : hors périmètre, même règle par présence de qscale.)

### E.2 Poids : BF16 + qscale_weight F32 (out, in/32) → e4m3 + E8M0 (`MODEL:133-181`)

```python
# W : (out, in) bf16 ; S : (out, in/32) float32, chaque S[o,b] DOIT être une puissance de 2 positive normale
#   (assert MODEL:140-146 : bits & 0x807FFFFF == 0, exposant biaisé dans [1,254])
e8m0[o,b] = (bits(S[o,b]) >> 23) & 0xFF            # uint8 ; S = 2**(e8m0 - 127)
bm, bn = out // S.shape[0], in // S.shape[1]       # = (1, 32)  (block_size_out=1, block_size_in=32)
scaled = W.view(m,1,n,32) / S.view(m,1,n,1)        # division bf16/fp32 → fp32, exacte (puissance de 2)
Wq = clamp(scaled, -448, 448).to(float8_e4m3fn)    # conversion PyTorch : arrondi au plus proche pair
# poids effectif : W_eff[o, 32b:32b+32] = fp(Wq[o, 32b:32b+32]) * 2**(e8m0[o,b]-127)
```

Bloc = 1 ligne de sortie × 32 colonnes d'entrée consécutives. wq (4096,3072) ↔ (4096,96) ;
wo (3072,4096) ↔ (3072,128) ; mtp_linear (3072,6144) ↔ (3072,192).

**Les poids BF16 sont-ils déjà exactement représentables ?** Le code ne le garantit PAS : il
re-quantifie avec clamp + arrondi, sans vérifier l'exactitude. C'est néanmoins très probable (le
checkpoint BF16+qscale est vraisemblablement un « fake-quant » de QAT : `W = e4m3 * 2^e`, représentable
exactement en bf16 car 4 bits significatifs ≤ 8). **À vérifier une fois hors-ligne** :

```python
r = (W.float().view(m,1,n,32) / S.view(m,1,n,1))
exact = (r.abs().max() <= 448) and all(r == dequant_e4m3(quant_e4m3(r)))
```

* si `exact` : `W_eff == W_bf16` bit à bit ⇒ utiliser directement `W_bf16` est **sans aucune erreur côté poids**.
* sinon : il faut utiliser `W_eff = e4m3(W/S)*S` (calculé une fois au chargement, stockable en float32/bf16) —
  ne PAS utiliser `W_bf16` brut.

Dans les deux cas, la recette sûre est : au chargement, `W_eff = dequant(quant(W, S))` et stocker `W_eff`.

### E.3 Activation : quantification dynamique par blocs de 32 (`mxfp8_utils.py:40-87`, noyau Triton `:116-190`)

Appliquée à **l'entrée x de chaque linéaire MXFP8**, ligne par ligne (par token), sur la dernière
dimension découpée en blocs de 32 consécutifs (in doit être multiple de 32 : 3072=96×32, 4096=128×32,
6144=192×32) :

```python
def mxfp8_quant_act(x):                         # x : (T, in) bf16 → fp32
    xb   = x.float().reshape(T, in//32, 32)
    amax = max(abs(xb), axis=-1)                # (T, in/32)
    amax = maximum(amax, FLT_MIN)               # 1.17549435e-38 (finfo(float32).tiny)
    sb   = ceil(log2(amax / 448.0)) + 127.0     # exposant biaisé ; fp32
    sb   = clip(sb, 0, 254)                     # uint8 E8M0
    xq   = to_e4m3( xb * 2.0**(127 - sb) )      # arrondi au plus proche pair ; |.| <= 448 garanti
    return xq, sb                               # valeur déquantifiée : x~ = fp(xq) * 2**(sb-127)
```

* Échelle = plus petite puissance de 2 `s` telle que `amax/s <= 448` (arrondi de l'exposant **vers le
  haut**), i.e. `amax/s ∈ (224, 448]`. Même convention que `pow2_scale` de C.4 (à l'epsilon près du
  `log2` flottant quand `amax/448` est exactement une puissance de 2 : `ceil(log2(.))` exact dans ce cas).
* Bloc tout à zéro : `sb = clip(ceil(log2(tiny/448))+127, 0, ..) = 0`, valeurs 0.
* Sur Blackwell l'implémentation est `flashinfer.mxfp8_quantize` (`mxfp8_utils.py:296-311`) — même
  définition OCP MX (supposé ; code externe non consultable : **ambiguïté mineure** sur l'arrondi
  des demi-cas).

### E.4 Produit

```python
y[t, o] = sum_b 2**(sb_x[t,b]-127) * 2**(e8m0_w[o,b]-127) * sum_{i in bloc b} fp(xq[t,i]) * fp(Wq[o,i])
        = sum_i x~[t,i] * W_eff[o,i]            # accumulation fp32 dans le noyau (cuBLASLt / CUTLASS / torch._scaled_mm)
y = bf16(y)                                      # out_dtype = dtype du modèle (mxfp8/pytorch.py:107-114)
```

Donc **exactement** : `y = bf16( x~ @ W_eff.T )` avec `x~ = dequant(mxfp8_quant_act(x))` en fp32
(l'ordre de sommation du GEMM GPU n'est pas spécifié ⇒ égalité à ~1 ulp bf16 près).

### E.5 `y = W_bf16 @ x` en float32 est-il acceptable ?

* Côté poids : oui si E.2 `exact` (sinon utiliser `W_eff`).
* Côté activation : c'est une **approximation**, pas une équivalence. e4m3 = 3 bits de mantisse :
  erreur d'arrondi relative par élément uniforme dans ±2^-4 (±6,25 %) pour les éléments dans les
  binades normales, soit ≈ 3,6 % RMS (2^-4/√3) par élément du même ordre que l'amax du bloc ; les
  éléments < amax·2^-15…2^-16 (sous le plus petit sous-normal e4m3 2^-9 rapporté à 448) tombent à 0,
  ceux entre 2^-9 et 2^-6 (×échelle) ont une erreur absolue ≤ 2^-10×échelle (sous-normaux).
  Erreurs indépendantes, moyenne nulle (arrondi au plus proche) ⇒ sur un produit scalaire de n=3072
  termes, erreur relative de sortie typique ≈ 3–4 % × (‖termes‖₂/|somme|), soit de l'ordre de
  **1–4 % RMS sur chaque sortie de linéaire** par rapport à la référence. Ce n'est pas un biais :
  c'est un bruit que le modèle a vu à l'entraînement (QAT, `qdynamic_act:true`).
* vLLM lui-même possède un repli officiel qui fait exactement cette approximation :
  `EmulationMxfp8LinearKernel` (`kernels/linear/mxfp8/emulation.py:21-34, 52-87`) déquantifie le poids
  en BF16 au chargement et exécute `F.linear(x_bf16, W_bf16)` **sans quantifier l'activation**
  (« Retain the existing A16 fallback for W8A8 checkpoints », `executed_activation_key → None`).
  ⇒ **approximation fonctionnellement acceptable** (le modèle génère correctement), mais les logits ne
  coïncident pas avec la référence GPU native (écarts de quelques 1e-2 relatifs, argmax parfois
  différents sur les tokens ambigus, top-k d'indexer différent près du seuil).
* Recommandation : implémenter `mxfp8_quant_act` (E.3) — ~15 lignes, O(in) par appel, vectorisable —
  et l'activer par défaut pour toute comparaison avec la référence ; garder un drapeau pour la
  désactiver (mode « A16 »). Émulation simple : `x~ = dequant(quant(x))` en float32 puis GEMM float32
  ordinaire avec `W_eff`.

Rappel e4m3 (OCP `float8_e4m3fn`) : 1 signe, 4 exposant (biais 7), 3 mantisse ; max 448 = 1.75·2^8 ;
plus petit normal 2^-6 ; sous-normaux multiples de 2^-9 ; pas d'infini ; NaN = 0x7F/0xFF.
`to_e4m3(v)` : arrondi au plus proche, demi-cas vers pair, saturation à ±448.

---------------------------------------------------------------------------------------------

## F. MTP (drafter séquentiel, depth 3) — `MTP:1-438` + spéculateur `vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py` (noté `TDAR`)

### F.0 Structure

Un **seul** module MTP (`n_layers:1`), réutilisé récursivement à chaque profondeur
(`CFG:885-889` : « single shared sequential MTP module repeated num_speculative_tokens times », `n_predict=1`).
Config dérivée (`CFG:850-939`) : `num_residual_streams = 1` (**résiduel simple**, pas de flux large,
pas de `*_connection/read_logit`), `layer_types=["full_attention"]` (mixer sparse MQA avec son propre
indexer, `index_topk_pattern=["F"]`), `ffn_layer_types=["moe"]`, `latent_moe_shortcut=True`
(`shortcut_moe:true`), `mtp_norm_strategy="megatron"`, `mtp_depth=3`.
Embedding (`tok_embeddings`) et tête (`output.weight`) = **ceux du tronc, partagés**
(`MTP:303-304, 219-224, 360-366, 437-438` ; `eagle/utils.py:140-146`). La tête n'est pas quantifiée.

Correspondance des tenseurs (`MTP:52-79`, `MODEL:234-273`) :

| Checkpoint | Rôle |
|---|---|
| `mtp_norm_e.weight` | RMSNorm de l'embedding du token |
| `mtp_norm_h.weight` | RMSNorm de l'état caché |
| `mtp_linear.weight` (3072, 6144) + qscale (3072,192) | projection d'entrée, **MXFP8** |
| `mtp_layers.0.attention_norm.weight` | RMSNorm pré-attention |
| `mtp_layers.0.attention.{wq,wk,wv,wo,indexer.*}` | sparse MQA + indexer (sections B, C) |
| `mtp_layers.0.ffn_norm.weight` | RMSNorm pré-FFN |
| `mtp_layers.0.shortcut_moe_pre_norm.weight` | RMSNorm de l'entrée « shortcut » du MoE routé |
| `mtp_layers.0.{gate, router_biases, routed_expert_*, shared_experts, experts.N}` | MoE latent (même module `MistralLatentMoE` que le tronc, `uses_wide_residual=False`) |
| `mtp_norm.weight` | RMSNorm finale du drafter |

`RMSNorm(x) = bf16( fp32(x) * rsqrt(mean(fp32(x)**2) + eps) * weight )`, `eps = norm_eps = 1e-5`
(`vllm/ir/ops/layernorm.py:9-21` ; `MTP:133-136, 230-231, 268`).
`RMSNorm(x, residual)` = « add puis norm » : `r' = bf16(fp32(x)+fp32(residual))` ; renvoie
`(RMSNorm(x+residual calculé en fp32), r')` (`ir/ops/layernorm.py:43-61`).

### F.1 Un passage du drafter (`MTP:273-297`, `MTP:167-192`)

Entrées par position : `e` = embedding (table partagée) d'un token, `h` = état caché (3072).

```python
def mtp_forward(tok_ids, h):                     # tok_ids : (N,), h : (N, 3072) ; positions ignorées (MTP:280)
    e  = tok_embeddings[tok_ids]                 # (N, 3072)
    e  = RMSNorm(e,  mtp_norm_e)                 # norm_strategy == "megatron"  (MTP:283-286)
    hn = RMSNorm(h,  mtp_norm_h)
    z  = concat([e, hn], axis=-1)                # ORDRE : [embedding | état caché]  (MTP:104-117, 288)  → (N, 6144)
    x0 = Lin(mtp_linear, z)                      # MXFP8 : z quantifié par blocs de 32 (192 blocs) (E)   → (N, 3072)

    # --- mtp_layers.0 : résiduel SIMPLE pré-norm (MTP:167-192) ---
    residual = x0
    na = RMSNorm(x0, attention_norm)             # (MTP:172-174)
    shortcut_in = x0                             # (MTP:178) — voir AMBIGUÏTÉ F.5
    a  = SparseMQA(na)                           # sections B+C ; q,k,v ET indexer lisent `na` (MTP:179)
    r1 = x0 + a                                  # (MTP:180) add+norm fusionné
    nf = RMSNorm(r1, ffn_norm)
    routed_in = RMSNorm(shortcut_in, shortcut_moe_pre_norm)       # (MTP:183-185)
    # MoE latent (moe.py:431-453) : forward(ffn_input=nf, router_input=routed_in, down_proj_input=routed_in)
    router_logits = gate(routed_in)
    routed = routed_expert_up_proj( routed_expert_norm( experts( routed_expert_down_proj(routed_in), router_logits ) ) )
    shared = shared_experts(nf)                  # les experts partagés lisent nf ; le routage et les experts routés lisent routed_in
    f  = routed + shared                         # (MTP:188-189)
    # --- sortie ---
    out = RMSNorm(f + r1, mtp_norm)              # (MTP:293-294) : résiduel final r2 = r1 + f, puis mtp_norm
    return out                                   # (N, 3072)

logits = out @ output.weight.T                   # tête PARTAGÉE du tronc (MTP:399-400), non quantifiée
#   (+ soft-cap tanh si la config définit softmax_tanh_gating, MTP:367-370 — absent des params Nano fournis)
```

`routed_expert_down_proj/up_proj` : BF16 purs si sans `qscale_weight` (`SCL:119-156`).

### F.2 Quelles entrées ? (`TDAR:339-389`, noyau `_prepare_prefill_inputs_kernel` `TDAR:443-500`)

* `h` au pas 0 = **sortie du tronc `last_hidden_states`**, c.-à-d. la valeur retournée par
  `MistralLarge5Model.forward` = lecture finale du résiduel large **APRÈS la norme finale `norm`**
  (`MODEL:762-768, 827-831` : `WideRead(wide_residual_readout, self.norm)` ; c'est exactement le vecteur
  sur lequel `output.weight` est appliqué). Cohérent avec `target_activation_layers:"-1"`.
  Pas d'états auxiliaires (ceux-ci ne servent qu'à eagle3, `TDAR:148-154`).
* Token : les ids du drafter sont ceux de la cible **décalés d'un cran** (`TDAR:484-492`) : à la
  position `p`, le drafter reçoit `(emb(tok[p+1]), h_tronc[p])` ; à la dernière position `P` il reçoit
  le token **qui vient d'être échantillonné** par la cible (`last_sampled`, ou le prochain token du
  prompt en préfill découpé). Commentaire source (`TDAR:352-354`) : « The output hidden state at
  position P and the token id at P+1 are used to draft the token at P+2 ».
  Donc : `e` = embedding du token **suivant** (P+1), pas du token précédent.

### F.3 Algorithme complet pour une séquence (`TDAR:103-270, 339-440` ; `autoregressive/speculator.py:232-275`)

Soit le tronc venant de traiter les positions `a..P` (tokens `tok[a..P]`, états `H[a..P]` post-norme),
et `tok[P+1]` le token échantillonné/accepté à partir de `H[P]`.

```python
# Pas 0 (« prefill » du drafter) : toutes les positions nouvellement validées, en un seul passage
ids = [tok[a+1], ..., tok[P], tok[P+1]]                  # décalés
out = mtp_forward(ids, H[a..P])                          # positions KV du drafter = a..P (mêmes que la cible)
#   → écrit K/V MTP et clés d'indexer MTP aux positions a..P ; chaque position p attend 0..p (causal)
d1  = sample(logits(out[P]))                             # brouillon du token P+2          (TDAR:374-383)
h1  = out[P]                                             # état récursif = sortie APRÈS mtp_norm (TDAR:384-387)

# Pas s = 1 .. D-1 (D = num_speculative_tokens, 3 pour depth 3) : un token à la fois
for s in 1..D-1:
    pos = P + s                                          # position et seq_len avancent de 1 (TDAR:592-600, 676-685)
    out = mtp_forward([d_s], h_s)                        # entrée : (emb(brouillon précédent), sortie MTP précédente)
    #   → écrit K/V MTP + clé d'indexer à la position P+s ; attend 0..P+s du cache MTP
    d_{s+1} = sample(logits(out))                        # brouillon du token P+s+2
    h_{s+1} = out                                        # (update_draft_inputs, TDAR:620-690)
# Résultat : brouillons [d1, d2, d3] = tokens proposés pour les positions P+2, P+3, P+4.
```

Remarques :
* Récursion : à la profondeur s ≥ 1, `h` est la **sortie du drafter (après `mtp_norm`)** de la
  profondeur précédente, qui repasse par `mtp_norm_h`. Le même jeu de poids sert à toutes les profondeurs.
* Échantillonnage du brouillon (`spec_decode/speculator.py:614-659`) : `argmax` en glouton ;
  sinon Gumbel-max avec la température de la requête (logits mémorisés pour la vérification).
* `mtp.depth = 3` est la profondeur d'entraînement ; le nombre de pas réellement exécutés est
  `num_speculative_tokens` (réglage serveur). Non vérifié dans les fichiers lus qu'il soit borné par
  `mtp_depth` — utiliser ≤ 3.

### F.4 Gestion du KV de la couche MTP

* La couche MTP a **son propre cache KV** (K,V de dim 256 par position) et **son propre cache de clés
  d'indexer** (128 dims), indexés par les mêmes positions absolues que la cible (le drafter réutilise
  positions / seq_lens / métadonnées d'attention de la cible, `TDAR:143-147`, `MTP:327-329`).
* L'entrée KV de la position `p` est calculée à partir de `(emb(tok[p+1]), H_tronc[p])` : elle ne peut
  être écrite qu'une fois `tok[p+1]` connu ⇒ le pas 0 (re)traite toujours toutes les positions que la
  cible vient de traiter, **tokens rejetés exclus** (`query_len -= num_rejected`, `TDAR:471-473`).
* Les entrées écrites aux pas s ≥ 1 (positions P+1.., issues d'états spéculatifs du drafter) sont
  **provisoires** : au cycle suivant, le pas 0 réécrit ces positions avec les vrais `H_tronc` et les
  vrais tokens (pour les positions acceptées) ; les positions rejetées sont simplement réécrites plus tard.
* Même sans brouillon demandé, le pas 0 est exécuté pour garder le KV du drafter synchronisé
  (`skip_sample`, `TDAR:370-372`).
* Séquence < 2048 : attention dense causale, comme B.7.
* dtype du cache : voir G-12 (params dit `mtp.dsa.fp8_kv_cache:false`, vLLM applique le dtype global).

### F.5 `shortcut_in` : l'entrée du bloc, avant l'attention

`MTP:173` fait `residual = hidden_states` puis `MTP:178` `shortcut_in = residual` (même objet tenseur),
puis `MTP:180` `normed_ffn, residual = post_attention_layernorm(attn_out, residual)` qui appelle
`ir.ops.fused_add_rms_norm.maybe_inplace` (`layernorm.py:89-96`). Avec l'implémentation native
(hors-place, `ir/ops/layernorm.py:43-61`) `shortcut_in` reste `x0`. Avec un noyau GPU **en place**
(permis par `maybe_inplace`, `ir/op.py:484-542`), `residual` est modifié en place et `shortcut_in`
(alias) vaut alors `x0 + a` au moment de `MTP:185`.
Deux lectures sont possibles à la seule lecture du code :

* « intention » (et analogue au tronc, où le shortcut MoE lit le résiduel à l'ENTRÉE du bloc, avant
  l'écriture du mixer : `MODEL:415-445, 476-477`) : `shortcut_in = x0` ;
* « comportement GPU possible » (alias en place) : `shortcut_in = x0 + a = r1`.

**Tranché par la mesure : `shortcut_in = x0`.** Le vrai modèle (Mistral 5 Nano), six prompts (anglais, français, code,
raisonnement, JSON), 200 tokens gloutons au plus par prompt, les mêmes 1 111 positions pour les deux lectures, sur le
processeur seul (Ryzen 9 3900X), où le calcul se reproduit au bit près. Une proposition est juste quand elle est le token
que le tronc choisit :

| `shortcut_in` | 1re proposition juste | 2 premières justes | 3 justes | justes d'affilée, en moyenne |
| --- | --- | --- | --- | --- |
| `x0` (avant l'attention) | 779 (70,1 %) | 519 | 328 | 1,46 |
| `x0 + a` (après) | 716 (64,4 %) | 414 | 244 | 1,24 |

Avec le tronc sur le GPU, les tokens choisis varient un peu d'une course à l'autre (le cache d'experts dépend de la VRAM
libre au chargement) et les taux avec eux, de quelques points ; l'ordre des deux lectures reste le même.

Le moteur n'a que la première lecture. Le scénario « The drafter of the real model proposes what the trunk then
chooses » (`LOCALMIND_TEST_DRAFT_TOKENS=200`, sans `LOCALMIND_TEST_GPU`) redonne les chiffres de la première ligne.

### F.6 Règle d'acceptation (résumé ; `spec_decode/rejection_sampler_utils.py:600-790`)

La cible traite ensuite `[tok[P+1], d1, d2, d3]` en un passage et produit ses propres distributions
pour les positions P+2, P+3, P+4 (+ P+5).
* **Glouton (T=0)** : `d_i` accepté ssi `argmax(logits_cible) == d_i` ; au premier refus on prend
  l'argmax de la cible et on jette la suite (`:650, :771`).
* **Échantillonnage** : accepté ssi `log p_cible(d_i) > log(u) + log p_draft(d_i)` avec `u ~ U(0,1)`
  (i.e. `u < p_cible/p_draft`, `:733`) ; au premier refus, rééchantillonnage depuis la cible
  (distribution résiduelle) ; arrêt à la première position rejetée.
* Si tout est accepté : 1 token bonus échantillonné par la cible à la position suivante.
  Sortie par cycle : entre 1 et D+1 tokens. Le résultat est distribué comme la cible seule
  (exactement identique en glouton) ⇒ **le MTP est une pure optimisation de vitesse ; on peut ne pas
  l'implémenter sans changer les sorties**.

---------------------------------------------------------------------------------------------

## D. Cache KV fp8 (`fp8_kv_cache:true`, `kv_cache_dtype="fp8_ds_mla"`) — `FP8C:21-66`

Ligne de cache par token : 528 octets = `[K e4m3 (256) | V e4m3 (256) | 4 float32]`, les 4 échelles
dans l'ordre `[sK0, sK1, sV0, sV1]` (K[0:128], K[128:256], V[0:128], V[128:256]) — **une échelle
puissance de 2 par groupe de 128 valeurs** (pas 32 comme MXFP8).

```python
def write_fp8_row(K, V):                         # K, V : (256,) bf16 (sorties de Lin(wk), Lin(wv))
    for part in (K, V):
        for g in (0, 1):
            x    = fp32(part[128*g : 128*g+128])
            amax = max(max(abs(x)), 448.0 * scale_floor)      # scale_floor = dsa.fp8_kv_cache_scale_floor = 0.0 (Nano)
            s    = fp32(amax / 448.0)
            s    = as_float32((as_uint32(s) + 0x7FFFFF) & 0x7F800000)   # puissance de 2 arrondie vers le haut ; 0 si amax==0
            inv  = 0.0 if s == 0 else 1.0 / s
            q8   = to_e4m3(clamp(x * inv, -448, 448))          # arrondi au plus proche pair
            store(q8, s)
# relecture : K~ = fp(q8_K) * sK (par groupe), V~ = fp(q8_V) * sV   — exact en bf16/fp32
```

(Identique à `pow2_scale` de C.4 ; `FP8C:54-61`.) Le token courant est lui aussi relu quantifié (B.3).
Le noyau d'attention utilise ensuite `K~`, `V~` (B.5).

**Garder la pleine précision (bf16) est-il un sur-ensemble sûr ?** Non au sens strict : ce n'est pas
bit-identique, c'est une *approximation de la référence* (qui est, elle, l'approximation fp8).
Écart : bruit d'arrondi e4m3 ≈ ±6 % max / ≈ 2–4 % RMS par composante de K~ et V~ ⇒ logits d'attention
perturbés de l'ordre de 1e-2·|q||k|/16 et sorties de quelques %. Mais :
* vLLM l'autorise explicitement : `supported_kv_cache_dtypes = ["auto","bfloat16","fp8_ds_mla"]`
  (`SMQA:171-175`), fp8 n'étant que le **défaut** pour « halve KV-cache footprint with matching
  accuracy; pass --kv-cache-dtype to override » (`models/config.py:2123-2128`). Le drapeau
  `dsa.fp8_kv_cache` signale un checkpoint **entraîné** avec ce cache (`SMQA:13-14`).
* ⇒ bf16/float32 = fonctionnellement sûr (qualité ≥), mais non conforme bit-à-bit.
  L'émulation exacte coûte ~10 lignes (quantifier-déquantifier K et V à l'écriture, stocker le résultat
  en float) : **recommandée par défaut**, avec option pleine précision.

---------------------------------------------------------------------------------------------

## G. Pièges et subtilités

1. **Mauvais fichier d'indexer** : `M/nvidia/indexer.py` (RoPE, SSMax, `fuse_*`) est l'indexer ML4.
   ML5/Nano utilise `IDX` = `M/mistral_large5/nvidia/indexer.py` (`SMQA:45`) : NoPE, pas de SSMax.
2. **NoPE** : aucune position dans q/k/v ni dans l'indexer ; `rope_theta` ignoré ; `common/rope.py`
   non utilisé par ces couches (`SMQA:719, 796-813` ; `IDX:571, 657-662`).
3. **Entrée de l'indexer = entrée normalisée du mixer** (`attention_norm`), pas le résiduel brut
   (`MODEL:530`, `SMQA:803-810`) ; puis `q_input_norm` (LayerNorm centrée, poids+biais, eps 1e-6)
   **seulement côté requête** ; `wk` et `weights_proj` lisent l'entrée **sans** `q_input_norm`
   (`IDX:658-661`).
4. **Deux eps différents** : RMSNorm du modèle 1e-5 (`norm_eps`) ; LayerNorm de l'indexer 1e-6
   (`dsa.norm_eps`, `IDX:606`).
5. **`k_norm` puis arrondi bf16 puis fp8** (`IDX:344-345`) ; k_norm calculée en fp32, variance /128.
6. **Planchers amax = 0.0** pour Nano (pas 1e-10) car `CFG:610-615` écrit toujours l'attribut
   (`IDX:592-605`). Bloc nul ⇒ échelle 0, valeurs 0, score 0.
7. **Échelle puissance de 2 arrondie VERS LE HAUT** partout (indexer `IDX:99-104`, cache KV `FP8C:55-60`,
   activations MXFP8 `mxfp8_utils.py:63-65`) ; granularités différentes : 128 (indexer q par tête, k par
   token ; cache KV par demi-vecteur) vs **32** (MXFP8 poids et activations).
8. **Score d'indexer** : ReLU appliquée **par tête au produit scalaire**, puis pondération par
   `w[t,h]` (signé, dépend de la requête), facteur `1/sqrt(128)/sqrt(4)` (`IDX:625`, `CPUL:117-126`).
   Pas de softmax, pas de biais. L'échelle de q est repliée dans les poids (exact car ReLU commute
   avec une échelle positive, `deep_gemm.py:722-724`).
9. **Top-k** : si `t+1 <= 2048` tout est pris dans l'ordre (`top_k_per_row.cu:369-389`) ; sinon ensemble
   non trié, **ex æquo non déterministes** (`top_k_per_row.cu:271-286`, `fused_mqa_topk.cu:267-269`).
   Sur Blackwell les logits d'indexer peuvent être réduits en BF16 (`models/config.py:74-84`) ⇒
   davantage d'ex æquo ; une implémentation fp32 est conforme « aux ex æquo près ».
10. **Le token courant fait partie de ses propres candidats** (clé d'indexer et K/V écrits avant le
    scoring/l'attention : `IDX:674-683`, `SMQA:176`) et il est relu **quantifié** fp8.
11. **Softmax** : uniquement sur les indices sélectionnés ; pas de masque causal dans le noyau
    (`TRI:100`) ; `p` est arrondi en bf16 avant le produit avec V mais `esum` utilise `p` fp32
    (`TRI:57, 118`) ; sortie bf16.
12. **dtype KV du MTP** : params.json donne `mtp.dsa.fp8_kv_cache:false`, et `CFG:927-928` pose bien
    `dsa_fp8_kv_cache=False` sur la config du drafter, MAIS aucun des fichiers lus ne relit cet
    attribut : le dtype vient de `cache_config.cache_dtype` global (mis à `"fp8_ds_mla"` dès que la
    cible a `index_topk`, `models/config.py:2121-2128` ; `Attention` lit `cache_config.cache_dtype`,
    `attention.py:306`). ⇒ dans vLLM la couche MTP semble utiliser **aussi** le cache fp8, contrairement
    à ce que dit params.json. **Ambigu** ; sans conséquence sur les sorties finales (le MTP n'influe
    que sur le taux d'acceptation). Suggestion : suivre params.json (pleine précision pour le MTP).
13. **Ordre de concat MTP = [embedding normé | état caché normé]** (`MTP:115`), embedding = token
    **suivant** (P+1) (`TDAR:352-354, 484-492`), état caché = sortie du tronc **après norme finale**
    (`MODEL:827-831`).
14. **Récursion MTP** : l'état réinjecté est la sortie **après `mtp_norm`** (`MTP:293-297`,
    `TDAR:384-387, 664-675`) et repasse par `mtp_norm_h`.
15. **`shortcut_in` du MTP** : l'entrée du bloc, malgré l'alias possible avec le résiduel modifié en place (F.5, `MTP:173-185`).
16. **MoE du MTP** : routeur + experts routés lisent `RMSNorm_shortcut(shortcut_in)` ; experts partagés
    lisent `ffn_norm(r1)` (`MTP:188`, `moe.py:431-453`).
17. **Présence de `qscale_weight` = critère MXFP8** ; sans lui : BF16 pur sans quantification
    d'activation (`SCL:159-198`, `MODEL:988-1019`). `qscale_act` toujours ignoré (`MODEL:944-945`).
    `indexer.wk`/`weights_proj` : jamais quantifiés (`IDX:620`). `output.weight` : jamais quantifié.
18. **qscale_weight doit être une puissance de 2 exacte** (assert `MODEL:140-146`) ; le poids est
    re-quantifié avec clamp ±448 + arrondi sans contrôle d'exactitude (`MODEL:178-180`) ⇒ vérifier une
    fois que `W_bf16 == dequant(quant(W_bf16))` (E.2), sinon utiliser `W_eff`.
19. **Activation MXFP8 = par ligne (token), blocs de 32 colonnes consécutives**, recalculée à chaque
    linéaire MXFP8 à partir de son entrée propre (`mxfp8_utils.py:40-87`) ; qkv partagent une seule
    quantification (une GEMM fusionnée, `SMQA:801-802`) ; `wo` quantifie la sortie d'attention concaténée
    (4096 = 128 blocs) ; `mtp_linear` quantifie la concat (6144 = 192 blocs) ; `wq_b` quantifie `q_in`.
20. **Repli officiel sans quantification d'activation** : `EmulationMxfp8LinearKernel`
    (`kernels/linear/mxfp8/emulation.py:28-34, 76-87`) ⇒ « A16 » toléré par vLLM, non bit-exact.
21. **Tête KV unique** : K et V (256) partagés par les 16 têtes ; `wo` prend 16×256 = 4096.
    Découpage de `qkv_proj` : `[q 4096 | k 256 | v 256]` (`SMQA:802`).
22. **Split-K / online softmax base 2** (`TRI:40-58, 715-735`) : ordre de sommation dépendant du nombre
    de SM du GPU ⇒ la référence elle-même n'est reproductible qu'à l'arrondi fp32 près.
23. **valid_counts** : le noyau s'arrête après `valid_counts[t]` entrées de `topk[t]` (`TRI:253-255`) ;
    les indices valides sont donc supposés tassés en tête de ligne (vrai pour les chemins top-k ci-dessus).
24. Clés de params.json `quantize_attn_projections`, `quantize_kv_a` : non retrouvées dans les
    fichiers lus (recherche globale `git grep` lancée mais non aboutie — clone partiel) ; ne pas s'y fier.
