# Quel chemin de la référence le moteur suit

Sources : le commit `16916ca` de `github.com/mistral/Mistral5-NemoChonk-Preview`, celui de [gdp.md](gdp.md) et de
[sparse-attention-mtp.md](sparse-attention-mtp.md). `M5/` abrège `vllm/models/mistral/mistral_large5/nvidia/`. Lu dans le source ; aucun
code de la référence n'a été exécuté.

La référence calcule la même couche par plusieurs chemins qui ne donnent pas les mêmes bits. Une égalité n'a donc de sens que
contre un chemin nommé.

- **Eager** : les modules PyTorch, une opération après l'autre. `VLLM_BATCH_INVARIANT=1` l'impose au résiduel
  (`M5/wide_residual.py:512-530`), et retire au GDP ses noyaux fusionnés (`M5/gdp.py:753, 1109`).
- **Triton** : un noyau qui écrit les flux, les relit, norme et quantifie. C'est celui que la référence prend d'elle-même sur une carte
  NVIDIA quand les poids et les flux sont en BF16 (`M5/wide_residual.py:116-248`).
- **CuTe** : la même chose avec la réduction entre plusieurs cartes (`M5/all_reduce_wide_residual.py`), et des flux en FP32. Sans objet sur une carte.

## Le chemin de chaque partie

| Partie | Chemin suivi par le moteur | Écart connu |
|---|---|---|
| Lecture des flux | commun : coefficient arrondi en BF16, somme en FP32 dans l'ordre des flux, résultat arrondi en BF16 | aucun avec Triton ; eager passe par un produit matriciel BF16 dont l'ordre n'est pas fixé |
| **Écriture des flux** | **Triton** : coefficients en FP32, un seul arrondi | eager arrondit trois fois (ci-dessous) |
| RMSNorm du bloc | eager : racine et division exactes | Triton prend le `rsqrt` de la carte |
| GDP, jeton à jeton | la récurrence séquentielle | la forme par morceaux de FLA n'est jamais égale au bit près ([gdp.md](gdp.md), §4.3) |
| Somme des experts d'un jeton | dans l'ordre du routeur | la référence les ajoute par additions atomiques : son ordre n'est pas déterminé |
| Ordre des sommes d'un produit | celui de `matvecBf16` et des noyaux qui le suivent | non fixé par la référence (P1 de [gdp.md](gdp.md)) |

Le moteur ne suit donc pas eager partout, contrairement à ce que dit [#315](https://github.com/BareNative/LocalMind/issues/315).

## L'écriture des flux

`u` est la sortie de la sous-couche, `x` un flux, `w = 2·sigmoid(write_logit)` et `r = 1 − max_forget·sigmoid(−retention_logit)`.

```
eager    x' = bf16( bf16(x · bf16(r)) + u · bf16(w) )      # M5/wide_residual.py:473-484, flux en BF16
Triton   x' = bf16( fma(u, w, x · r) )                      # M5/wide_residual.py:178-183
moteur   x' = bf16( fma(u, w, x · r) )                      # lm::kernels::writeStreams, write_streams.comp, steps.hip, steps.metal
```

Les flux sont en BF16 parce que `residual_in_fp32` est faux par défaut (`M5/model.py:700`) et que `params.json` n'en dit rien.

Sur les 216 coefficients de chaque sorte du checkpoint de Nano :

| Coefficient | Étendue | Plus grand écart quand on l'arrondit en BF16 |
|---|---|---|
| rétention `r` | 0,9001 à 0,9672 | 0,0019, soit la moitié du pas de BF16 à cet endroit (1/256) |
| écriture `w` | 3·10⁻¹⁸ à 2,0 | 0,38 % de sa valeur |

L'écart de la rétention s'applique à chaque écriture du même flux et toujours dans le même sens. Il est de la taille de l'arrondi BF16 du
flux lui-même, qui va, lui, tantôt dans un sens tantôt dans l'autre.

Le moteur garde le chemin Triton : c'est celui que la référence sert par défaut. Prendre eager changerait les réponses sur tous les
backends, et rien ici ne dit que le modèle en serait plus juste. L'effet sur les logits n'est pas mesuré.
