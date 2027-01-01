# Puces Apple par Metal

[Architecture](README.md) · [Protocole de mesure](mesures.md) · [ADR 0072](../adr/0072-metal-par-le-peripherique-a-flux.md), [ADR 0073](../adr/0073-prompts-metal-par-tuiles.md),
[ADR 0074](../adr/0074-experts-en-memoire-partagee.md), [ADR 0191](../adr/0191-calculer-les-matrices-arrondies-par-metal.md)

`localmind --metal` dit ce que Metal montre de la machine. Il faut une puce Apple (M1 ou plus récente) et macOS 15 :
le moteur s'en sert alors sans qu'on le demande ([ADR 0192](../adr/0192-piloter-les-puces-apple-par-metal-par-defaut.md)), et Vulkan calcule ailleurs. `--device-api vulkan`
impose Vulkan ; si `--device-api metal` est demandé et que Metal ne peut pas, Vulkan calcule et la raison est donnée.

## Formes et précisions

Chaque ligne est comparée au processeur par les scénarios, sur un Apple M2. Aucune autre puce n'a été essayée.

| Calcul | Précisions | Scénario |
|---|---|---|
| Produit d'une matrice | BF16, FP8 (échelle par 32 poids), GGUF Q8_0, Q6_K, Q4_K | « Metal products against the CPU » |
| La même matrice par plusieurs vecteurs | BF16 et FP8 par tuiles ; GGUF un vecteur à la fois | le même |
| Matrices arrondies sur huit ou six bits | un vecteur, ou plusieurs par tuiles, avec les mêmes bits | « The products of a prompt on a GPU give a token the same bits in any chunk » |
| Experts routés, choix fixé par l'hôte | MXFP4, activations en flottants ou en int8 | « Metal experts against the CPU » |
| Routage et experts dans un programme | MXFP4, activations en flottants | « Routed experts in one GPU program compute what the CPU computes » |
| Mélangeur GDP, normes, activation | flottants, constantes en BF16 | « A GDP mixer in one GPU program computes what the CPU computes » |
| Attention creuse | flottants | « A sparse attention in GPU programs computes what the CPU computes » |
| Encodeur de vision | BF16, attention complète en flottants | « Metal products and attention of the vision encoder against the CPU » |

Les moteurs entiers (Mistral 5, denses, GGUF, vision) passent aussi par Metal dans tous les scénarios qui prennent un GPU. Sur le
checkpoint synthétique, les logits diffèrent de ceux du processeur de 2,1e-7.

La CI de macOS compile le backend ; la machine de GitHub a un GPU virtuel, que LocalMind refuse. Les noyaux n'y sont donc exécutés
que lorsque le job tourne sur un vrai Mac.

## Vulkan et Metal, opération par opération

Temps médians sur un Apple M2, par les mêmes appels, avant l'[ADR 0194](../adr/0194-lire-huit-lignes-cote-a-cote-sur-metal.md), qui accélère les produits Metal en FP8 et ceux d'un seul vecteur. La machine servait aussi à autre chose : les écarts de moins de 30 % ne prouvent
rien.

| Opération | Vulkan (MoltenVK) | Metal |
|---|---:|---:|
| Envoyer et recevoir 64 flottants | 202 µs | 140 µs |
| 100 arrondis de 3072 flottants, dans l'ordre | 3,64 ms | 0,32 ms |
| 20 produits FP8, 3072 × 3072 | 52,9 ms | 9,8 ms |
| 20 produits FP8, 8192 × 3072 | 129 ms | 23,8 ms |
| Un produit BF16, 12288 × 4096 | 12,8 ms | 2,4 ms |
| 32 produits BF16, 4096 × 4096 | 157 ms | 2,8 ms |
| 32 produits FP8, 8192 × 3072 | 235 ms | 7,5 ms |
| Dix experts, de l'hôte et retour | 4,9 ms | 1,9 ms |
| Vision : 6144 × 2048 par 1024 vecteurs | 54,8 ms | 69,1 ms |
| Vision : 2048 × 6144 par 1024 vecteurs | 74,5 ms | 68,2 ms |
| Vision : attention sur 1024 positions, 16 têtes | 136 ms | 134 ms |

La vision ne gagne rien à Metal : son attention soumet une tête à la fois et reste à travailler. Pour refaire ces mesures :
`LOCALMIND_TEST_TIMING=1 build/localmind_tests --exact "Speed of a device through each API that drives it"`, et `"Speed of the vision
operations through each API that drives a device"`.

## Mémoire

Les experts sont écrits par le processeur là où le GPU les lit ; le tronc est dans une mémoire que le GPU seul atteint (ADR 0074). Ce
que Metal dit pouvoir garder résident (`workingSetBytes`) borne ces allocations : au-delà, elles sont refusées et le cache
d'experts est plus petit. `Device::expertDestination()` donne l'adresse d'un emplacement d'expert, où une lecture du
disque peut arriver sans copie (#174). Les emplacements se suivent sans remplissage : ceux de Mistral 5 font 816 pages de 4096 octets
et sont donc alignés ; pour une autre géométrie, c'est à celui qui lit de le vérifier.

Pour refaire la comparaison des arènes :
`LOCALMIND_TEST_TIMING=1 build/localmind_tests --exact "Cost of private and shared expert arenas on Metal"`.
