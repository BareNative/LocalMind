# Spécification exacte — couche « GDP » (Gated DeltaProduct) de Mistral 5 Nano

Cible : réimplémentation C++ CPU / mono-GPU, sans tensor-parallel (tp_size = 1), sans batch,
sans décodage spéculatif (num_spec = 0).

## 0. Sources et conventions de citation

Racine : le dépôt `github.com/mistral/Mistral5-NemoChonk-Preview`, commit `16916ca8d880553d3fa46e40715654c1b6d2f2c3`.

| Abréviation | Fichier |
|---|---|
| `gdp.py` | `vllm/models/mistral/mistral_large5/nvidia/gdp.py` |
| `prep.py` | `.../nvidia/gdp_decode_prep.py` |
| `logdecay.py` | `.../nvidia/gdp_log_decay.py` |
| `fp8_scales.py` | `.../nvidia/fp8_scales.py` |
| `model.py` | `.../nvidia/model.py` |
| `wide_residual.py` | `.../nvidia/wide_residual.py` |
| `conv.py` | `vllm/model_executor/layers/mamba/ops/causal_conv1d.py` (blob récupéré via `git show`) |
| `layernorm.py` | `vllm/model_executor/layers/layernorm.py` (blob) |
| `fla_norm.py` | `vllm/third_party/flash_linear_attention/ops/layernorm_guard.py` (blob) |
| `fla_rec.py` | `vllm/third_party/flash_linear_attention/ops/fused_recurrent.py` (blob) |
| `fla_chunk.py` | `vllm/third_party/flash_linear_attention/ops/chunk.py` (blob) |
| `fla_l2.py` | `vllm/third_party/flash_linear_attention/ops/l2norm.py` (blob) |
| `mamba_utils.py` | `vllm/model_executor/layers/mamba/mamba_utils.py` (blob) |
| `cfg_mistral.py` | `vllm/transformers_utils/configs/mistral.py` (blob) |
| `modelopt.py` | `vllm/model_executor/layers/quantization/modelopt.py` (blob) |
| `tests` | `tests/models/nemotron_shortcut/test_gdp_kernels.py` |

Aucun code du dépôt n'a été exécuté.

**Niveau de confiance.** Tout ce qui suit est lu dans le source, SAUF deux noyaux externes absents
du dépôt : FlashInfer « Cake » (`flashinfer.cake_gdp.cake_gated_delta_product_mtp`, décodage GPU fp32)
et cuDNN « Frost » (`cudnn.linear_attention.ops.gdp`, prefill SM100+). Leur sémantique est déduite
(a) de leurs docstrings/arguments dans `gdp.py`, (b) du noyau FLA vendorisé qui est leur repli
strictement équivalent (`gdp.py:454-511`, `fla_rec.py:103-149`), (c) de la récurrence de référence
des tests (`tests:65-81`). Ces trois sources concordent. Voir §6 (P17) pour la réserve sur les tests.

## 0.1 Dimensions (Nano)

```
D   = 3072   # dim / hidden_size
Hk  = 24     # n_qk_heads   (linear_num_key_heads)
Hv  = 24     # n_v_heads    (linear_num_value_heads) ; Hk == Hv exigé (cfg_mistral.py:556-564)
Dk  = 128    # qk_head_dim
Dv  = 64     # v_head_dim
NH  = 3      # num_householder
K   = 4      # conv_kernel_size
eps_norm = 1e-5  # norm_eps -> rms_norm_eps (cfg_mistral.py:228)

q_dim   = Hk*Dk      = 3072     (gdp.py:723)
k_dim   = Hk*NH*Dk   = 9216     (gdp.py:724)
v_dim   = Hv*NH*Dv   = 4608     (gdp.py:725)
out_dim = Hv*Dv      = 1536     (gdp.py:726)
C       = q_dim+k_dim+v_dim = 16896   # canaux de la convolution (gdp.py:875-877)
```

**Confirmation des facteurs 3** : 9216 = 24·3·128, 4608 = 24·3·64, 72 = 24·3 : chaque token produit
NH = 3 paires (k_j, v_j) et 3 forces β_j par tête, mais **une seule** requête q et **un seul**
decay par tête (`gdp.py:723-726, 742-745`). La configuration est traduite en
`linear_num_householder = gdp["num_householder"]` (`cfg_mistral.py:565-572`).

## 1. Correspondance checkpoint → rôle (point 4 de la demande)

Préfixe checkpoint `layers.N.attention.` → module `model.layers.B.self_attn.` (`model.py:241-258, 276-303`).

| Tenseur checkpoint | Forme | Module vLLM | Rôle |
|---|---|---|---|
| `wq.weight` | (3072, 3072) | `wqkv_gate` bloc 0 | q brut = Wq·x |
| `wk.weight` | (9216, 3072) | `wqkv_gate` bloc 1 | k brut (3 clés/tête) |
| `wv.weight` | (4608, 3072) | `wqkv_gate` bloc 2 | v brut (3 valeurs/tête) |
| `wo_gate.weight` | (1536, 3072) | `wqkv_gate` bloc 3 | logits z de la porte de sortie « mamba2 » |
| `w_decay.weight` | (24, 3072) | `w_decay_beta` bloc 0 | logit de decay a (1/tête) |
| `w_beta.weight` | (72, 3072) | `w_decay_beta` bloc 1 | logits β (3/tête) |
| `q_conv1d.weight` | (3072, 4) | `conv1d` bloc 0 | filtre depthwise des canaux q |
| `k_conv1d.weight` | (9216, 4) | `conv1d` bloc 1 | filtre depthwise des canaux k |
| `v_conv1d.weight` | (4608, 4) | `conv1d` bloc 2 | filtre depthwise des canaux v |
| `decay.A_log` | (24,) | `A_log` (fp32) | base du log-decay |
| `decay.dt_bias` | (24,) | `dt_bias` (fp32) | biais du logit de decay |
| `o_norm.weight` | (1536,) | `o_norm.weight` | gain RMSNorm par canal (pas par groupe) |
| `wo.weight` | (3072, 1536) | `o_proj` | projection de sortie |

Sources : empilement `wqkv_gate = [wq, wk, wv, wo_gate]`, `w_decay_beta = [w_decay, w_beta]`,
`conv1d = [q_conv1d, k_conv1d, v_conv1d]` (`model.py:1044-1046` et `1169-1178` ; tailles
`gdp.py:732-738, 742-748, 779-785`). `decay.A_log → self_attn.A_log`, `decay.dt_bias → self_attn.dt_bias`
(`model.py:251-254`), `wo → o_proj` (`model.py:255-256`). Aucun biais nulle part (`bias=False`).

**Empilement** = concaténation sur l'axe des lignes (axe de sortie), dans l'ordre indiqué :

```
W_qkvg  (18432, 3072) = concat_rows[wq(3072) ; wk(9216) ; wv(4608) ; wo_gate(1536)]
W_db    (   96, 3072) = concat_rows[w_decay(24) ; w_beta(72)]
W_conv  (16896,    4) = concat_rows[q_conv1d(3072) ; k_conv1d(9216) ; v_conv1d(4608)]
```

**Disposition des canaux** (identique pour la sortie de la projection, l'état conv et les lignes de `W_conv`) :

```
canal c dans [0, 3072)            : q, tête h = c // 128, dim d = c % 128
canal c = 3072 + kc, kc<9216      : k, tête h = kc // (3*128), update j = (kc // 128) % 3, d = kc % 128
canal c = 12288 + vc, vc<4608     : v, tête h = vc // (3*64),  update j = (vc // 64) % 3,  d = vc % 64
```

soit `q.view(Hk, Dk)`, `k.view(Hk, NH, Dk)`, `v.view(Hv, NH, Dv)` : **tête-majeur, puis update, puis dim**
(`gdp.py:938-959` ; confirmé par les formules d'indices de `prep.py:151-167`).

Lignes de `w_beta` : ligne r = h*3 + j (tête-majeur) : `beta.unflatten(-1, (Hv, NH))` (`gdp.py:961-964`) ;
confirmé par `prep.py:228-229` (`j = row - HEADS ; update = j % UPDATES ; head = j // UPDATES`).

**Poids conv** : `W_conv[c, i]`, i = 0..3, est utilisé tel quel (pas de retournement, pas de dimension
intermédiaire (C,1,4)) ; i = 3 multiplie le token courant, i = 0 le token t−3 (§2.3).

## 2. DÉCODAGE pas à pas (un token)

### 2.1 Entrées / état

```
x      : (3072,)  BF16   # sortie de attention_norm (RMSNorm d'entrée du bloc), déjà normée.
                         # La MÊME x alimente wqkv_gate et w_decay_beta (model.py:524-528, gdp.py:1526-1552).
conv_state : (C=16896, 3)  BF16   # 3 dernières ENTRÉES BRUTES de la conv (= sorties de W_qkvg[:16896]·x
                                  # des tokens t-3, t-2, t-1 ; colonne 0 = plus ancien). Zéro au départ.
S          : (Hv=24, Dv=64, Dk=128)  FP32   # mémoire associative par tête ; S[h] : R^Dk -> R^Dv. Zéro au départ.
```

### 2.2 Pseudo-code numpy

```python
import numpy as np
f32 = np.float32

def bf16(a):  # arrondi au plus proche pair vers bfloat16, résultat stocké en fp32
    ...

def gdp_decode_step(x, conv_state, S, W):
    # ---- (1) projections ---------------------------------------------------  gdp.py:1535-1555
    y   = bf16(W.qkvg @ x)            # (18432,) ; GEMM BF16 (voir P1 pour la précision interne)
    mixed = y[:16896]                 # q|k|v bruts (pré-conv)                    gdp.py:1536-1542
    z     = y[16896:]                 # (1536,) logits de la porte de sortie
    db  = bf16(W.db @ x)              # (96,)  ; toujours BF16, jamais quantifié   gdp.py:739-748
    a_logit  = db[:24]                # (24,)   logit de decay par tête           gdp.py:1553-1555
    b_logit  = db[24:].reshape(24, 3) # (Hv, NH) tête-majeur                      gdp.py:961-964

    # ---- (2) conv causale depthwise, largeur 4, SANS biais, puis SiLU ------  prep.py:91-115 ; conv.py:887-895,1107
    s0, s1, s2 = conv_state[:, 0], conv_state[:, 1], conv_state[:, 2]   # s0 = t-3 (le plus ancien)
    acc  = np.zeros(16896, f32)
    acc += s0.astype(f32)    * W.conv[:, 0].astype(f32)
    acc += s1.astype(f32)    * W.conv[:, 1].astype(f32)
    acc += s2.astype(f32)    * W.conv[:, 2].astype(f32)
    acc += mixed.astype(f32) * W.conv[:, 3].astype(f32)   # colonne 3 <-> token courant
    acc  = acc / (1 + np.exp(-acc))                       # SiLU = x*sigmoid(x), en fp32
    conv = bf16(acc)                                      # réécrit dans le tampon BF16 (prep.py:114)
    conv_state[:, 0], conv_state[:, 1], conv_state[:, 2] = s1, s2, mixed   # on stocke l'entrée BRUTE

    # ---- (3) découpage en têtes --------------------------------------------  gdp.py:938-959
    q = conv[:3072]        .reshape(24, 128)        # (Hk, Dk)
    k = conv[3072:12288]   .reshape(24, 3, 128)     # (Hk, NH, Dk)
    v = conv[12288:16896]  .reshape(24, 3, 64)      # (Hv, NH, Dv)

    # ---- (4) portes, en FP32 -----------------------------------------------  gdp.py:672-681, 930-936
    t   = a_logit.astype(f32) + W.dt_bias             # (24,)
    sp  = np.where(t <= 20.0, np.log(1 + np.exp(t)), t)   # F.softplus(beta=1, threshold=20)
    g   = -np.exp(W.A_log) * sp                       # log-decay <= 0
    # Nano : decay.lower_bound = null -> PAS de clamp. Sinon : g = max(g, lower_bound)  (gdp.py:679-680)
    beta = 1 / (1 + np.exp(-b_logit.astype(f32)))     # (24, 3) sigmoid en fp32

    # ---- (5) règle delta « produit » : decay, NH écritures, puis lecture ----  gdp.py:122-147 ; fla_rec.py:124-149
    o = np.empty((24, 64), f32)
    for h in range(24):
        Sh = S[h]                                     # (64, 128) fp32
        Sh *= np.exp(g[h])                            # decay UNE fois par token (avant la 1re écriture)
        for j in range(3):                            # j croissant : 0, 1, 2
            kj = k[h, j].astype(f32)
            kh = kj / np.sqrt(np.sum(kj * kj) + 1e-6) # L2 ; eps DANS la racine ; pas de facteur d'échelle sur k
            r  = v[h, j].astype(f32) - Sh @ kh        # (64,) résidu ; v N'EST PAS normalisé
            Sh += np.outer(beta[h, j] * r, kh)        # S <- S + beta * (v - S k) k^T
        qh = q[h].astype(f32)
        qh = qh / np.sqrt(np.sum(qh * qh) + 1e-6)
        o[h] = (Sh @ qh) * f32(128 ** -0.5)           # lecture APRÈS les écritures ; scale = Dk^-0.5
    o = bf16(o).reshape(1536)                         # tampon de sortie en dtype du modèle (gdp.py:1559-1561)

    # ---- (6) porte de sortie « mamba2 » + RMSNorm par tête ------------------  gdp.py:792-798, 1572 ; layernorm.py:367-393
    u  = o.astype(f32) * (z.astype(f32) / (1 + np.exp(-z.astype(f32))))   # o * SiLU(z), AVANT la norme
    ug = u.reshape(24, 64)
    rstd = 1 / np.sqrt(np.mean(ug * ug, axis=-1, keepdims=True) + f32(1e-5))   # eps DANS la racine, moyenne sur 64
    n  = bf16((ug * rstd).reshape(1536) * W.o_norm.astype(f32))           # gain par canal (1536 valeurs)

    # ---- (7) projection de sortie -------------------------------------------  gdp.py:767-775, 1572
    return bf16(W.wo @ n)                             # (3072,) ; ajouté au flux résiduel par l'appelant
```

### 2.3 Détails par étape

**(1) Projections.** `qkv_gate = wqkv_gate(qkv_gate_input)` puis `split([q+k+v, out_dim])` (`gdp.py:1535-1542`).
`decay_beta = w_decay_beta(hidden_states)` puis `split([Hv, Hv*NH])` (`gdp.py:1544-1555`). Entrée = `normed`
(`model.py:524-528`). Sorties en BF16 (dtype du modèle).

**(2) Convolution.** Depthwise (un filtre de 4 taps par canal), causale, sans biais (`bias=None`,
`gdp.py:1317, 1420, 1433`), activation `"silu"` (`gdp.py:1318, 1421, 1434`).
Ordre des taps : `acc = s0*w0 + s1*w1 + s2*w2 + x*w3`, où `w_i = W_conv[c, i]` et s0 est l'entrée la plus
ancienne (`prep.py:66-76` pour le chargement des 4 colonnes, `prep.py:102-106` pour la somme ;
noyau générique `conv.py:887-895` (col0..col2 = état[0..2]), `conv.py:953-961` (w_col0..3), `conv.py:~1012-1022`
(j=3 ↔ x courant)). Produits et accumulation en **FP32** dans cet ordre exact (`prep.py:100-106`,
`conv.py:~1098` « FP32 products avoid BF16 rounding »). SiLU = `acc / (1 + exp(-acc))`
(`prep.py:107`, `conv.py:1107-1108`). Sortie arrondie en BF16 (écrite dans `mixed_qkv`).
L'activation s'applique aux **trois** groupes q, k, v (un seul appel sur les 16896 canaux).
Mise à jour de l'état : décalage à gauche puis ajout de l'entrée brute (`prep.py:94-99, 115`).

**(3)/(4) Portes.** `compute_log_decay` (`gdp.py:672-681`) : `-exp(A_log.float()) * softplus(decay.float() + dt_bias)`.
`A_log`/`dt_bias` sont des paramètres FP32 (`gdp.py:786-789`) chargés depuis BF16 (conversion exacte).
Le signe : g ≤ 0, le facteur multiplicatif est `exp(g) ∈ (0, 1]`. Softplus = `F.softplus` par défaut
(β=1, seuil 20 : linéaire au-delà ; explicite dans `logdecay.py:31-35`). β = `sigmoid(beta_logits.float())`
en FP32 (`gdp.py:935-936` ; « en bf16, tout β > ~0.998 s'arrondit à 1 », aussi `gdp.py:291-293`).
Les logits eux-mêmes sont arrondis en BF16 avant ces calculs (sortie de GEMM BF16 ; dans le chemin fusionné
`prep.py:314-324` accumule en fp32 puis stocke dans `out = hidden_states.new_empty(...)` BF16, `prep.py:579`).

**(5) Règle delta / « Householder ».** Par token (`gdp.py:169-171` : « each token applies its decay, then its
num_householder delta-rule updates, then reads the state with q ») :

```
S  <- exp(g) * S
pour j = 0..NH-1 :   S <- S (I - beta_j k̂_j k̂_j^T) + beta_j v_j k̂_j^T
o  = Dk^-1/2 * S q̂
```

Le facteur `(I − β k̂ k̂ᵀ)` est une réflexion de Householder généralisée (vraie réflexion seulement pour β = 2 ;
ici β ∈ (0,1) : contraction le long de k̂). Le produit de NH = 3 facteurs par token donne le nom
« DeltaProduct ». Il n'y a **aucun** autre usage des réflexions : pas de matrice de Householder séparée
à la lecture ; la lecture est un simple produit S·q̂.

Implémentation de référence (`_expand_householder_updates`, `gdp.py:122-147`) : chaque token est déplié en NH
pas d'une règle delta gatée ordinaire ; seul le pas 0 porte g (les autres g = 0 → exp = 1), seul le dernier
pas porte q (les autres q = 0 → sortie ignorée ; `0/sqrt(0+1e-6) = 0`, pas de NaN) ; la sortie gardée est
celle du dernier pas (`gdp.py:203, 511`). Pas élémentaire (`fla_rec.py:124-149`) :

```
b_q = q / sqrt(sum(q^2) + 1e-6) ; b_k = k / sqrt(sum(k^2) + 1e-6)     # 129-130
b_q = b_q * scale                                                     # 131 ; scale = K^-0.5 (645-646, gdp.py:344)
b_h *= exp(g)                                                         # 134-135
b_v -= sum(b_h * b_k[None,:], 1)                                      # 140
b_v *= beta                                                           # 145
b_h += b_v[:,None] * b_k[None,:]                                      # 147
b_o  = sum(b_h * b_q[None,:], 1)                                      # 149
```

Tout en FP32 dans le noyau (`.to(tl.float32)` à chaque chargement). Indices de l'état : `S[h, v, k]`
(`gdp.py:181, 883-887`). Référence indépendante concordante : `tests:65-81`
(`decay→ for j: key=norm(k[:,j]); residual=v−S·key; state += β·residual ⊗ key → (S·norm(q))/KEY**0.5`,
`_normalize = x * rsqrt(sum(x²) + 1e-6)`).

**(6) o_norm + porte.** `RMSNormGated(out_dim, eps=rms_norm_eps, group_size=Dv, norm_before_gate=False,
activation="silu")` (`gdp.py:792-798`), appelé `o_norm(output, gate)` (`gdp.py:1572`).
`norm_before_gate=False` ⇒ `x = x * silu(z)` **puis** RMSNorm de groupe (`layernorm.py:375-376` ;
noyau GPU `fla_norm.py:123-127`). Groupe = une tête de 64 canaux ; `variance = mean(x², dim=-1)`,
`x * rsqrt(variance + eps)` (`layernorm.py:383-386`, `fla_norm.py:146`), puis multiplication par
`weight` de taille 1536 (un gain par canal, `layernorm.py:386` ; `fla_norm.py:154-156` avec
`stride_w_group = group_size`). Pas de biais, pas de soustraction de moyenne. Calcul en FP32, sortie
recastée dans le dtype d'entrée (BF16) (`layernorm.py:367-369, 392`).
La porte « mamba2 » est donc : **SiLU** (pas sigmoid) de `wo_gate·x`, multipliée élément par élément à la
sortie de la règle delta, **avant** la normalisation.

**(7) wo.** `o_proj` linéaire sans biais (1536 → 3072), `gdp.py:767-775, 1572`.

## 3. État par couche (point 2)

| État | Forme | dtype | Contenu | Init |
|---|---|---|---|---|
| récurrent `S` | (Hv, Dv, Dk) = (24, 64, 128) | **float32** | S[h, v, k] | zéros |
| conv | (C, K−1) = (16896, 3) | **BF16** | 3 dernières entrées brutes q\|k\|v (pré-conv, pré-SiLU), colonne 0 = t−3 | zéros |

- Formes : `state_shape` (`gdp.py:867-888`) ; `conv_dim = key_dim + NH*(key_dim + value_dim) = 3072 + 3*(3072+1536) = 16896`,
  `conv_len = K − 1 + num_spec = 3`. La disposition mémoire vLLM est (C, 3) ou (3, C) selon
  `is_conv_state_dim_first()` (`gdp.py:879-882`) : détail d'allocation sans effet mathématique.
- dtypes : `state_dtype` (`gdp.py:890-902`) : conv = dtype du cache (= dtype du modèle, BF16, quand
  `mamba_cache_dtype = auto`, `mamba_utils.py:120`) ; récurrent = **float32 quand `mamba_ssm_cache_dtype == "auto"`**
  (« as the trainer keeps it »). Si l'utilisateur force un autre dtype (ex. bfloat16), S est arrondi à
  chaque pas (`fla_rec.py:162-166`) : dépend de la config serveur ; défaut = fp32.
- L'état conv couvre **toutes** les projections convoluées : q (3072) + k (9216) + v (4608). Ni la porte
  `wo_gate` ni decay/β ne passent par la convolution ni n'ont d'état.
- Mémoire par couche : S = 24·64·128·4 = 786 432 octets ; conv = 16896·3·2 = 101 376 octets.

## 4. PREFILL (séquence de T tokens) (point 3)

### 4.1 Version séquentielle naïve équivalente

```python
def gdp_prefill(X, conv_state, S, W):      # X : (T, 3072) BF16
    return np.stack([gdp_decode_step(X[t], conv_state, S, W) for t in range(T)])
```

avec `conv_state` et `S` à zéro pour une séquence neuve. C'est mathématiquement la définition ; les chemins
optimisés ci-dessous n'en diffèrent que par l'arrondi.

### 4.2 Ce que fait vLLM

1. Projections identiques, sur T lignes (`gdp.py:1535-1555`).
2. Conv : `causal_conv1d_fn` sur toute la séquence (`gdp.py:1416-1427`). Mêmes taps, mêmes produits FP32,
   même SiLU (`conv.py:356-512`, produits `conv.py:471`, SiLU `conv.py:501-502`). Sans état initial les
   entrées antérieures sont **zéro** (`conv.py:174-187`) ; avec état initial on lit les 3 dernières colonnes
   (`conv.py:120-139`). En fin de séquence l'état reçoit les 3 dernières entrées brutes ; si T < 3 :
   décalage de l'ancien état (ou zéros si pas d'état) (`conv.py:190-290`). ⇒ bit à bit identique à T mises
   à jour unitaires (même ordre d'accumulation).
3. Règle delta — deux implémentations selon le matériel :
   - **cuDNN « Frost »** (SM100/103/107 seulement, `gdp.py:705-707, 1467-1508`) : noyau natif DeltaProduct,
     lit/écrit S directement dans le pool ; lignes des séquences neuves mises à zéro (`gdp.py:1468-1470`) ;
     `scale = Dk^-0.5`, L2 et sigmoid(β) et log-decay calculés dans le noyau (`gdp.py:344-354`) ; β logits
     castés en FP32 avant (`gdp.py:291-293`). Non vérifiable dans le dépôt (bibliothèque externe).
   - **FLA par chunks** (repli, `gdp.py:1509-1524` → `gated_delta_net_prefill`, `gdp.py:160-203`) :
     dépliage en T·NH pas (§2.3-(5)), `chunk_gated_delta_rule(..., use_qk_l2norm_in_kernel=True)`,
     chunks de `FLA_CHUNK_SIZE = 64` **pas dépliés** (soit ⌊64/3⌋ ≈ 21,3 tokens : les frontières de chunk
     tombent au milieu d'un token, sans conséquence mathématique). État initial = `ssm_state[idx]`, mis à
     zéro si pas d'état (`gdp.py:1509-1510`) ; état final recasté dans le dtype du pool (`gdp.py:1524`).
4. o_norm, porte, wo : identiques, ligne par ligne.

### 4.3 Différences numériques prefill vs décodage (aucune différence mathématique)

- FLA chunk : q̂ et k̂ sont normalisés par un noyau séparé et **ré-arrondis en BF16** avant la récurrence
  (`fla_chunk.py:115-117`, `fla_l2.py:139-146` : sortie dans le dtype d'entrée) ; en décodage ils restent FP32.
  La matrice intra-chunk A est en FP32 puis `solve_tril(..., output_dtype=k.dtype)` en BF16
  (`fla_chunk.py:43-53`). g doit être FP32 (`gdp.py:179`). L'entrée ne peut pas être FP32
  (`fla_chunk.py:228-231`). Forme WY par chunk : somme dans un autre ordre que token par token.
- Ordre de grandeur de l'écart toléré par les tests : sorties `atol=2e-2, rtol=2e-2`, état final
  `atol=5e-3, rtol=2e-2` sur 200 tokens (`tests:236-246`, « The kernel sums in chunks, the reference token by
  token: over 200 tokens a few state entries drift by ~2.5e-3 »).
- Une implémentation C++ séquentielle en FP32 (§4.1) est la référence la plus fidèle à l'entraînement
  (« In float32 as in training », `gdp.py:935`) ; elle ne reproduira pas bit à bit vLLM en prefill.
- Points de contrôle du cache de préfixe tous les 64 tokens (`gdp.py:437-451`) : mécanisme de cache, sans
  effet sur le résultat.

## 5. Quantification pour Nano (point 5)

Chaîne de décision lue dans le code :

1. `params.json.quantization` de Nano (`fp8_e4m3`, `BLOCK`, blocs (1, 32), `use_ue8m0_for_qscales: true`)
   satisfait `_is_ocp_mxfp8` (`cfg_mistral.py:277-284`) ⇒ traduit en config ModelOpt
   `quant_algo = "MXFP8"`, `exclude_modules = ["*lm_head", "*output", ...]` (`cfg_mistral.py:319-340`).
   (`quantize_attn_projections` et `qdynamic_act` ne sont **pas lus** par cette fonction.)
2. `exclude_ml5_modules_without_fp8_scales` (`fp8_scales.py:42-116`, appelée depuis
   `vllm/model_executor/models/config.py:2083-2088`) lit les noms de tenseurs du safetensors.
   `_has_fp8_weight_scales(names, ("attention.wo_gate", "attention.w_beta", "attention.w_decay"))`
   (`fp8_scales.py:26, 175-198`) : s'il n'existe **aucun** `…qscale_weight` / `…weight_scale` pour ces poids,
   il ajoute le motif `model.layers.{i}.self_attn.*` pour **chaque** couche `linear_attention`
   (`fp8_scales.py:159-172`). Docstring du module : « ML5 checkpoints keep DeltaNet mixers … in BF16 without
   exporting `qscale_weight` for them » (`fp8_scales.py:3-10`), log « Serving %s in BF16 » (`fp8_scales.py:102-106`).
3. `is_layer_excluded` fait correspondre ce motif à `…self_attn.wqkv_gate` et `…self_attn.o_proj`
   (`modelopt.py:251-288`) ⇒ méthode linéaire non quantifiée.
4. `w_decay_beta` et `conv1d` sont construits avec `quant_config=None` dans tous les cas (`gdp.py:746, 783`).

**Conclusion pour Nano (GDP sans `qscale_weight`) : toutes les projections GDP (wq, wk, wv, wo_gate, wo,
w_decay, w_beta) et les filtres conv restent en BF16. Il n'y a PAS de quantification en ligne des poids.**
Le code ne calcule jamais d'échelle à la volée : une couche ciblée MXFP8 sans `qscale_weight` fait échouer
le chargement (`assert not pending_bf16, "MXFP8 target layers missing qscale_weight"`, `model.py:1023-1025`) ;
les échelles viennent toujours du checkpoint (`model.py:944-974`).

**Activations d'entrée** : l'entrée de `wqkv_gate` n'est pré-quantifiée (MXFP8 dynamique,
`QuantizedActivation`) que si la couche linéaire expose la clé `kMxfp8Dynamic`
(`wide_residual.py:533`, `get_input_quant_key`). Une couche BF16 n'expose pas de clé ⇒ `qkv_gate_input`
est le tenseur BF16 normé ordinaire ⇒ **pas de quantification fp8 des activations** dans le chemin GDP de Nano.
`w_decay_beta` lit de toute façon `hidden_states` non quantifié (`gdp.py:1546, 1551`).

Réserves :
- Le test porte uniquement sur `wo_gate`/`w_beta`/`w_decay`. Si certains seulement avaient des échelles :
  `ValueError` (« they must all be scaled or none », `fp8_scales.py:192-197`). Si `wq/wk/wv/wo` avaient des
  `qscale_weight` alors que `wo_gate` n'en a pas, le code les déquantifierait/ignorerait côté BF16
  (`model.py:986-1021`) — cas non applicable ici d'après l'énoncé.
- L'exclusion est sautée pour `load_format ∈ {sharded_state, runai_streamer_sharded}` et si
  `hybrid_layer_pattern` est absent (`fp8_scales.py:71-76`).
- Si un checkpoint GDP **avait** des échelles (anciennes conversions, « earlier conversions scaled them »,
  `fp8_scales.py:6`), `wqkv_gate` et `o_proj` seraient MXFP8 (poids fp8_e4m3 par blocs de 32 en entrée,
  échelles puissances de 2 ue8m0, activation quantifiée dynamiquement) ; `w_decay_beta`/`conv1d` resteraient BF16.
- Je n'ai pas lu le sous-arbre `quant_utils`/noyaux MXFP8 : sans objet pour Nano.

## 6. Pièges et subtilités (point 6)

| # | Piège | Source |
|---|---|---|
| P1 | La précision **interne** des GEMM BF16 (`wqkv_gate`, `o_proj`, `torch.mm`) n'est pas fixée par le code (cuBLAS / CUTLASS). Seul le chemin fusionné decay/β est explicite : accumulation FP32, par blocs de 2048, puis `sum`. Recommandation : accumuler en FP32 (ou plus), arrondir la sortie en BF16. | `gdp.py:1535, 1636` ; `prep.py:314-324` |
| P2 | Ordre des blocs : `[q, k, v, gate]` et `[decay, beta]` (decay AVANT beta, alors que `w_beta` est plus gros). | `model.py:1044-1045, 1170-1175` ; `gdp.py:734, 744` |
| P3 | k et v sont **tête-majeur puis update** `(H, NH, D)`, pas `(NH, H, D)`. Les noyaux les transposent en interne. | `gdp.py:953-958, 143-144, 288-289` |
| P4 | β : ligne `h*3 + j`. Le chemin fusionné le stocke « update-majeur » puis re-transpose : ne pas s'y tromper en lisant `prep.py`. | `gdp.py:961-964` ; `prep.py:228-229, 481-486` |
| P5 | Conv : colonne **3** du poids ↔ token courant, colonne 0 ↔ t−3. Pas de retournement du noyau. | `prep.py:102-106` ; `conv.py:887-895, 953-961` |
| P6 | L'état conv contient l'entrée **brute** (avant conv et SiLU), en BF16. | `prep.py:97-99` ; `conv.py:200-222` |
| P7 | SiLU après la conv sur q, k **et** v ; ensuite q et k sont L2-normalisés, v ne l'est pas. | `gdp.py:1318, 1421` ; `fla_rec.py:128-130` |
| P8 | L2 : `x / sqrt(sum(x²) + 1e-6)` — eps = **1e-6 à l'intérieur** de la racine (pas `max(norm, eps)`, pas `norm + eps`). | `fla_rec.py:129-130` ; `fla_l2.py:139-140` ; `tests:60-62` |
| P9 | Facteur d'échelle **128^-0.5 ≈ 0.0883883** appliqué à q̂ (donc à la sortie), pas à k. C'est `Dk^-0.5` (dimension de clé), pas `Dv^-0.5`. | `fla_rec.py:131, 645-646` ; `gdp.py:344` ; `tests:81` |
| P10 | Decay appliqué **une fois par token**, avant la première des 3 écritures ; les écritures j=1,2 n'ont pas de decay. | `gdp.py:132-134, 139-140` |
| P11 | Lecture **après** les 3 écritures du token courant (le token « se voit » lui-même). | `gdp.py:134, 138, 169-171` ; `fla_rec.py:147-149` |
| P12 | `g = −exp(A_log)·softplus(a + dt_bias)` : `dt_bias` est ajouté **dans** le softplus ; `exp(A_log)` multiplie à l'extérieur ; signe négatif. Softplus à seuil 20. Pas de clamp pour Nano (`lower_bound = null`) ; s'il existait : `clamp_min` sur le **log**-decay. | `gdp.py:678-680` ; `logdecay.py:31-35` |
| P13 | β = sigmoid en **FP32** obligatoirement (BF16 sature à 1.0 au-dessus de ~0.998, ce qui change la dynamique). Les logits, eux, sont des BF16. | `gdp.py:291-293, 935-936` |
| P14 | Sortie de la règle delta arrondie en **BF16** avant la porte/norme (tampon `hidden_states.new_empty`). | `gdp.py:1559-1561` ; `fla_rec.py:150` |
| P15 | Porte « mamba2 » = `o * SiLU(z)` **avant** RMSNorm (`norm_before_gate=False`). Le nom du paramètre est trompeur. Activation `"silu"`, pas `"sigmoid"`. | `gdp.py:796-797` ; `layernorm.py:375-376` |
| P16 | o_norm : RMS **par tête** (groupes de 64), eps = **1e-5 dans la racine** (`rsqrt(mean(x²)+eps)`), gain de 1536 valeurs distinctes, pas de biais. Attention : la valeur par défaut FLA est 1e-6, mais c'est `rms_norm_eps` = 1e-5 qui est passé. | `gdp.py:792-798` ; `layernorm.py:383-386` ; `fla_norm.py:146` |
| P17 | Les tests `tests/models/nemotron_shortcut/test_gdp_*.py` visent `NemotronShortcutGDPMixer` (autre module, absent du clone), pas `MistralGDPAttention`. Leur récurrence de référence (`_step`) utilise le même noyau Cake et concorde avec `gdp.py`, mais ce n'est pas un test direct de ce fichier. `test_gdp_prefill_paths.py` teste un front-end fusionné de cet autre module. | `tests:22-28, 65-81` |
| P18 | État récurrent FP32 par défaut ; ne pas le stocker en BF16 (dérive). | `gdp.py:894-901` |
| P19 | Chemin décodage fusionné (`gdn_decode_prep`) exige K = 4 exactement ; sinon repli sur le noyau générique. Même mathématique. | `gdp.py:1104-1110` ; `prep.py:17, 536` |
| P20 | Lignes de padding / slot nul : pas de mise à jour d'état, sortie mise à zéro — sans objet hors batching. | `gdp.py:1272-1273` ; `prep.py:87-88` |
| P21 | `Hk == Hv`, `output_gate == "mamba2"`, `decay.activation == "softplus"` sont **exigés** ; toute autre config lève une erreur. | `cfg_mistral.py:552-564` |
| P22 | Les positions ne sont pas utilisées (pas de RoPE dans GDP). | `gdp.py:1532-1534` |
| P23 | `csrc/rocm/rdna35_gdn_chunked.cu` : noyau chunké AMD ; applique aussi `scale` à q au chargement (l.316). Non nécessaire pour la spec, non analysé en détail. | `rdna35_gdn_chunked.cu:195-199, 316` |

## 7. Points restant ambigus (dits explicitement)

1. Sémantique interne de Cake et de cuDNN Frost : externes au dépôt (cf. §0). Risque faible : trois sources
   indépendantes concordent.
2. Précision interne des GEMM BF16 (P1) : non spécifiée ; écart attendu ≤ 1 ulp BF16 sur les sorties.
3. `mamba_ssm_cache_dtype` / `mamba_cache_dtype` : options serveur ; la spec suppose `auto` (S en FP32, conv en BF16).
4. Arrondi BF16 de q̂/k̂ dans le prefill FLA (§4.3) : propre à ce chemin ; à ne pas reproduire pour une
   implémentation séquentielle.
