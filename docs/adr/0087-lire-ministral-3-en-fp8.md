# 0087. Lire Ministral 3 dans ses poids FP8, avec les noyaux FP8 existants

- **Statut** : proposée
- **Date** : 2026-12-24
- **Tickets et PR liés** : #146, #10 ; complète les ADR 0004 et 0019

## Contexte

Ministral 3 est un modèle dense, mais ses poids sont publiés en FP8 (E4M3). Chaque matrice a deux échelles, une pour ses poids et une pour son activation. Ses positions passent par YaRN,
et ses requêtes grandissent avec la position. Le moteur dense refusait les trois.

Les noyaux FP8 du moteur de Mistral 5 lisent un exposant par bloc de 32 poids, et rien d'autre : une échelle quelconque n'y entre pas.

## Décision

- **Les codes du fichier vont aux noyaux FP8 tels quels**, avec des exposants qui valent tous 1. Le produit arrondit l'activation à `FP8(x / échelle)`, puis multiplie le
  résultat par les deux échelles. Aucun noyau n'est ajouté : le processeur, Vulkan, HIP, CUDA et Metal lisent déjà ce format.
- **Les poids restent dans le fichier projeté**, sans copie. Les exposants sont un seul tableau, que toutes les matrices partagent.
- **YaRN et `llama_4_scaling` suivent `transformers`** (`Ministral3ForCausalLM`), que `tools/gen_dense_reference.py` fait tourner sur un petit modèle aléatoire. Ses 16 tokens dépassent trois
  fois le contexte d'entraînement. L'écart au plus grand des logits est de 6·10⁻⁶ sur des valeurs de l'ordre de 10.
- **Seule la disposition Mistral est lue** (`params.json`). Toute autre quantification est refusée, et le modèle n'est alors pas proposé.

Mesures sur `mistralai/Ministral-3-8B-Instruct-2512` (Ryzen 9 3900X, Radeon AI PRO R9700), génération gloutonne, une exécution par case :

| Modèle | Poids sur la carte | Vulkan | HIP | Processeur |
|---|---:|---:|---:|---:|
| Ministral 3 8B, FP8 | 8,7 Go | 27,1 tokens/s | 26,4 tokens/s | 2,3 tokens/s |
| Ministral 8B 2410, BF16 | 15,0 Go | 26,1 tokens/s | 28,1 tokens/s | non mesuré |

Les réponses en anglais et en français sont correctes. Elles ne sont pas les mêmes mot pour mot entre le processeur et la carte. Sur 121 tokens lus un à un :

| Comparaison | Écart quadratique moyen des logits, FP8 | Même premier choix, FP8 | Écart, BF16 (Ministral 8B 2410) |
|---|---:|---:|---:|
| Processeur contre lui-même, un plongement sur sept décalé d'un millionième | 0,102 | 116 sur 121 | 0,0024 |
| Vulkan contre processeur | 0,108 | 118 sur 121 | 0,0019 |
| HIP contre processeur | 0,110 | 117 sur 121 | 0,0020 |
| Vulkan contre HIP | 0,105 | non compté | 0,0018 |

L'écart vient donc de l'arrondi des activations en FP8, qui amplifie toute différence infime, et non d'un noyau. Un premier choix ne change que là où le processeur sépare les deux tokens de moins de
0,16, pour des logits qui montent à 24.

## Alternatives écartées

- **Convertir les poids en BF16 au chargement** : deux fois la mémoire, et l'arrondi des activations resterait à faire.
- **Fondre l'échelle des poids dans les exposants par bloc** : elle n'est pas une puissance de deux.
- **Exiger une échelle commune à `wq`, `wk` et `wv`**, comme vLLM, qui les fond en une matrice. Les 34 couches publiées l'ont, et l'activation n'y est donc arrondie qu'une fois pour les trois ; mais le format
  ne le garantit pas, et rien ici n'en dépend.

## Conséquences

- Les images restent refusées avec ce modèle (#11 les traite pour Mistral 5).
- Mistral Small 4 a besoin en plus de l'attention latente et des experts routés : #146 reste ouvert pour lui.
- Un texte glouton de Ministral 3 peut différer d'un matériel à l'autre. Les scénarios comparent donc les chemins sur un petit modèle, où l'écart reste mesurable.
