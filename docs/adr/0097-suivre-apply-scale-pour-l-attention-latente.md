# 0097. Suivre `apply_scale` pour les scores de l'attention latente

- **Statut** : proposée
- **Date** : 2026-12-25
- **Tickets et PR liés** : #146 ; remplace, dans l'ADR 0096, le choix de l'échelle des scores

## Contexte

L'ADR 0096 laissait un point à confirmer avec les poids publiés de Mistral Small 4. YaRN peut multiplier les scores de l'attention par (0,1·ln 128 + 1)² ≈ 2,2, et les sources ne s'accordent pas :

| Source | Facteur des scores |
|---|---:|
| `params.json`, publié avec les poids : `apply_scale: false` | 1 |
| vLLM, qui lit `params.json` | 1 |
| `config.json`, publié avec les poids : `mscale_all_dim: 1.0` | 2,2 |
| `transformers` et llama.cpp, qui en partent | 2,2 |

Le moteur suivait `transformers`. Les poids (121 Go) ont été téléchargés, et les deux facteurs essayés sur la carte. Le coût est celui du token qui vient vraiment, en nats par token ; moins vaut mieux.

| Texte | Tokens | 0,7 | 1 | 1,5 | 2,2 |
|---|---:|---:|---:|---:|---:|
| Français, sans conversation | 256 | 3,216 | 3,206 | 3,412 | 3,604 |
| Anglais, sans conversation | 256 | 2,467 | 2,458 | 2,526 | 2,647 |
| C++, sans conversation | 256 | 1,794 | 1,808 | 1,798 | 1,885 |
| Déclaration de 1789, récitée en réponse | 295 | 0,048 | 0,044 | 0,046 | 0,074 |
| Discours de Gettysburg, récité en réponse | 198 | 0,005 | 0,005 | 0,009 | 0,022 |
| Document de 600 tokens, recopié en réponse | 204 | | 0,068 | | 0,065 |

Le facteur 1 est meilleur que 2,2 sur cinq textes, et l'écart du sixième est dans le bruit. Pris un à un, seuls le premier texte (0,39 ± 0,10 sur ses 128 premiers tokens) et le quatrième (0,029 ± 0,014) dépassent
deux erreurs types. Entre 0,7 et 1, ces textes ne départagent rien : c'est `params.json` qui désigne 1.

llama.cpp, avec d'autres poids (GGUF Q4) et un code indépendant, donne les mêmes coûts que LocalMind à chaque facteur : 3,18 contre 3,15 avec 1, et 3,52 contre 3,54 avec 2,2, sur 128 tokens de français. Il préfère
aussi 1 sur les trois premiers textes. La différence vient donc du facteur, et non du reste du moteur.

## Décision

**Le facteur des scores suit `apply_scale`**, comme celui des composantes tournées de Ministral 3 : absent quand il vaut `false`, (0,1·ln f + 1)² sinon. Avec une attention latente, les composantes tournées ne le
reçoivent jamais, comme dans la référence.

`tools/gen_dense_reference.py` écrit les logits des deux lectures pour le même petit modèle. Pour la première, il retire à `transformers` son facteur, et rien d'autre.

## Alternatives écartées

- **Garder le facteur de `transformers`.** C'est la référence du reste, mais elle prédit moins bien avec les poids publiés, et contredit le fichier que LocalMind lit.
- **Retirer le facteur dans tous les cas.** Un modèle dont les paramètres le demandent serait mal calculé.

## Conséquences

- Avec les poids publiés, Mistral Small 4 répond correctement en français et en C++. Une même question reçoit la même réponse, mot pour mot, avec Vulkan, HIP et le processeur seul.
- Les logits de LocalMind s'écartent maintenant de ceux de `transformers` pour ce modèle, à dessein.
- La carte s'écarte du processeur de 0,37 en moyenne quadratique, pour des logits de 4,9, et choisit le même premier token 81 fois sur 100. Le processeur s'écarte autant de lui-même (0,39, et 80 fois sur 100)
  quand le facteur change d'un cent-millième : c'est l'amplification des arrondis FP8 que décrit l'ADR 0087, plus forte ici.
- Le débit est de 2,3 à 3,5 tokens/s avec une Radeon AI PRO R9700, et de 1,7 sur le processeur seul (Ryzen 9 3900X, 96 Go de mémoire, machine partagée). La carte garde environ 1 100 des 4 608 experts, et les autres
  ne tiennent pas tous en mémoire.
