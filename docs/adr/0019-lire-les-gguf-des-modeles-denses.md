# 0019. Lire les fichiers GGUF des modèles denses, pour trois formats

- **Statut** : proposée
- **Date** : 2026-12-19
- **Tickets et PR liés** : #10, #61

## Contexte

Les modèles Mistral denses sont le repli des petites configurations (#10). Le moteur les lit en BF16 safetensors, soit deux
octets par poids, et c'est ce qui les tient hors de portée de ces configurations. Les fichiers GGUF quantifiés publiés pour les
mêmes modèles sont listés par LocalMind mais pas exécutés. Tailles relevées sur Hugging Face (dépôts `mistralai` pour les
safetensors, `bartowski` pour les GGUF), en Go :

| Modèle | BF16 | Q8_0 | Q6_K | Q4_K_M |
| --- | --- | --- | --- | --- |
| Mistral 7B Instruct v0.3 | 14,5 | 7,7 | 6,0 | 4,4 |
| Mistral Nemo Instruct 2407 | 24,5 | 13,0 | 10,1 | 7,5 |
| Mistral Small 24B Instruct 2501 | 47,1 | 25,1 | 19,4 | 14,3 |

Une machine de 16 Go ne charge aucun de ces modèles en BF16 à côté de son système ; en Q4_K_M, elle tient le 7B et Nemo.
Une carte de 16 Gio reçoit Small 24B en Q4_K_M, à peu de marge.

Lire ces fichiers demande : un lecteur du conteneur GGUF et de ses métadonnées ; la correspondance des noms de tenseurs et de
l'ordre des lignes de `wq`/`wk` ; un noyau par format sur le CPU (AVX2, AVX-512, NEON) et un shader par format sur le GPU.
Les projets qui écrivent ces fichiers en proposent des dizaines de formats.

## Décision

Nous lisons nativement les fichiers GGUF des modèles Mistral denses, sans dépendance, pour les formats **Q8_0, Q6_K et
Q4_K** — ceux que contiennent les fichiers Q8_0, Q6_K et Q4_K_M. Les autres formats restent listés, avec la raison pour
laquelle ils ne sont pas exécutés.

- Le tokenizer reste lu dans `tekken.json` ou `tokenizer.model.v3` du dépôt d'origine, qui sont comparés à `mistral-common` ;
  les métadonnées de tokenizer du GGUF ne sont pas lues.
- La référence reste le moteur BF16 (ADR 0004) : un noyau quantifié se compare, sur le CPU, au produit flottant des poids
  qu'il déquantifie, et le moteur entier au moteur BF16 chargé avec ces mêmes poids déquantifiés.
- Le travail est découpé dans un ticket de #10 : le conteneur et le CPU d'abord, le GPU ensuite.

## Alternatives écartées

- **Ne pas lire les GGUF** : le moteur dense reste réservé aux machines qui ont de la place pour du BF16, donc peu utile comme
  repli des petites configurations.
- **Dépendre de llama.cpp ou de ggml** : un second moteur à côté du nôtre, avec ses propres placements, et une dépendance dans
  un projet qui n'en a presque aucune.
- **Lire tous les formats GGUF** : chaque format coûte un noyau par jeu d'instructions et un shader ; les trois retenus
  couvrent les fichiers les plus courants.
- **Quantifier nous-mêmes les safetensors au chargement** : il faudrait télécharger le BF16, deux à trois fois plus gros, et
  choisir une quantification dont la qualité n'aurait été mesurée nulle part.

## Conséquences

Les petites configurations exécutent des modèles denses qu'elles ne pouvaient pas charger. Cela coûte des noyaux et des
shaders à maintenir pour des formats définis hors du projet, et la qualité des réponses d'un fichier quantifié dépend de celui
qui l'a produit. Si les formats courants changent, la liste se revoit dans une nouvelle ADR. Les modèles quantifiés en FP8 et
à RoPE étendue (Ministral 3) ne sont pas concernés.
