# 0099. Lire les prompts par les matrices coopératives BF16 et FP8 du pilote

- **Statut** : proposée
- **Date** : 2026-12-26
- **Tickets et PR liés** : #406, #403 ; complète l'[ADR 0076](0076-prompts-vulkan-par-tuiles-a-ordre-garde.md)

## Contexte

L'ADR 0076 a écarté les matrices coopératives : à peine plus rapides que nos tuiles, avec un ordre des sommes propre au pilote, donc
des bits qui changeaient avec le découpage du prompt. Leur shader mettait les poids à l'échelle de FP16, coupait chaque entrée en deux
moitiés et passait par la mémoire partagée.

Le pilote RADV offre maintenant, en 16 × 16 × 16, `bf16 × bf16 → f32` (`VK_KHR_shader_bfloat16`) et des composantes E4M3
(`VK_EXT_shader_float8`) : les deux formats de notre tronc, sans échelle ni moitiés.

Produit d'une matrice de 9216 × 3072 sur une Radeon AI PRO R9700 (RADV, Mesa 26.2.4), par une sonde à part, poids hors du cache (six
copies à tour de rôle), le meilleur de six séries :

| Jetons | BF16 | FP8, codes convertis en BF16 | FP8 des deux côtés | Tuiles de l'ADR 0076 |
|---:|---:|---:|---:|---:|
| 32 | 0,122 ms | 0,124 ms | 0,124 ms | 0,73 ms |
| 128 | 0,336 ms | 0,390 ms | 0,362 ms | |
| 512 | 1,35 ms | 1,51 ms | 1,41 ms | |

Les tuiles ont été chronométrées par un autre programme, avant l'ADR 0081. Les groupes ont ici 32 jetons ; 64 par groupe descendent à
0,9 et 1,2 ms pour 512 jetons.

**Un jeton a les mêmes bits où qu'il soit** : recopié à quatre places, avec 16, 32 ou 64 jetons par groupe et des morceaux de 16 à
2 048 jetons, il donne à chaque fois les mêmes. Ces bits ne sont pas ceux de `matvec`.

## Décision

- **`Program::matmat` prend un drapeau `reordered`** : l'appelant accepte que l'appareil ordonne les sommes à sa façon. Sur un appareil
  sans ces produits, le drapeau ne change rien. `Device::reorderedProducts()` dit s'il en a.
- **`coopmat_bf16.comp` et `coopmat_fp8.comp`** calculent 16 lignes et 32 jetons par groupe. Les entrées sont d'abord rangées en BF16
  par `pack_tokens.comp` : toutes celles du tronc le sont déjà, l'arrondi n'y change rien.
- **Les poids FP8 sont convertis en BF16 dans le shader**, ce qui est exact, et chaque somme de 32 colonnes prend ensuite l'échelle de
  sa ligne. Multiplier FP8 par FP8 ne gagnerait que quelques pour cent et demanderait les codes et les échelles de chaque entrée.
- **La matrice seule décide** si ces produits servent (16 lignes au moins, une largeur multiple de 16, ou de 32 en FP8), jamais le
  nombre de jetons.
- **Le moteur lève le drapeau pour tous les jetons d'un prompt dont personne ne veut les logits**, un morceau d'un seul jeton compris.
  Le dernier jeton du prompt, les jetons générés et la vérification spéculative gardent `matvec` et ses bits.
- **Aucune mesure à l'ouverture ne choisit entre tuiles et matrices coopératives** : la réponse changerait d'une ouverture à l'autre,
  puisque les bits diffèrent. Un pilote qui offre les types les utilise ; `LOCALMIND_NO_COOPMAT=1` les retire, pour comparer.
- **Les shaders sont essayés à la configuration** : un `glslc` qui ne connaît pas ces types les laisse de côté, et le reste se construit.

## Alternatives écartées

- **FP8 des deux côtés** : voir la décision.
- **Une mesure à l'ouverture, comme `tilesFrom()`** : elle convient aux tuiles parce qu'elles ne changent aucun bit.
- **Les mêmes produits pour les jetons générés** : un jeton seul y coûte le temps de 32, trois fois celui d'un `matvec`.

## Mesures

Mistral 5 Nano sur la même carte, prompt de 1 999 jetons par morceaux de 32, `--vram 26`, même profil d'experts à chaque course
([mesures.md](../inference/mesures.md)). Cinq paires à ordre alterné, même binaire, avec et sans `LOCALMIND_NO_COOPMAT=1` (médianes) :

| | Sans | Avec |
|---|---:|---:|
| Lecture du prompt | 60,4 jetons/s | 72,5 jetons/s |
| Mixers GDP | 9,25 s | 5,64 s |
| Experts partagés | 4,49 s | 2,51 s |
| Attention creuse | 4,48 s | 4,45 s |
| Experts routés | 14,9 s | 15,1 s |

Les rapports des paires vont de 1,18 à 1,22, médiane 1,19. Les dix réponses de 24 jetons sont les mêmes, ce qui ne dit rien de la qualité
sur un texte plus long ; le calcul reste à la même distance de celui du processeur (tests). Les experts manqués diffèrent de 0,3 % entre
les bras : les derniers bits changent quelques routes.

## Conséquences

- Un état gardé d'un tour précédent vient en partie de jetons générés, donc de `matvec` : relire toute la conversation depuis le début
  peut donner d'autres derniers bits que la reprendre.
- Il existe deux arithmétiques d'un prompt selon l'appareil. Les écarts entre appareils existaient déjà (ADR 0035).
- lavapipe n'offre pas ces types : la CI n'exécute que le repli. Les scénarios tournent sur une carte qui les a.
- L'attention creuse n'y gagne rien : son temps est dans ses étapes par jeton. Dans les mixers, ce sont maintenant les trois étapes par
  jeton de la récurrence qui dominent ; l'ADR 0091 est à mesurer de nouveau.
- Seuls des pilotes RADV sur RDNA 4 ont été essayés.
