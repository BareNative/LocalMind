# 0096. Lire Mistral Small 4 dans le moteur dense, et garder en cache ses vecteurs latents

- **Statut** : proposée
- **Date** : 2026-12-24
- **Tickets et PR liés** : #146 ; complète les ADR 0004 et 0087

## Contexte

Mistral Small 4 (`mistralai/Mistral-Small-4-119B-2603`) a les poids FP8, YaRN et les requêtes croissantes de Ministral 3. Deux choses l'en séparent :

- **Une attention latente.** Les clés et les valeurs d'une position viennent d'un vecteur de 256 composantes, commun aux 32 têtes, et la RoPE ne tourne que la moitié de chaque clé.
- **Un mélange d'experts.** Chaque couche ajoute à un expert partagé 4 experts choisis sur 128. Un expert pèse 25 Mo, et tous ensemble 116 Go sur les 121 Go publiés.

Le moteur de Mistral 5 connaît les experts routés, mais ses mixers, ses formats et son cache d'experts sont écrits pour NemoChonk.

## Décision

- **Le moteur dense reçoit ces deux parties**, optionnelles. Le reste (FP8, RoPE, tête, échantillonnage, reprise d'une conversation) est commun avec Ministral 3.
- **Le cache garde le vecteur latent, pas les clés ni les valeurs.** Il est gardé après l'arrondi FP8 que font les produits de la référence, donc sans perte en BF16. Les 64 composantes tournées
  sont en FP32. Une position coûte 768 octets par couche, au lieu de 16 Kio pour des clés et des valeurs en BF16.
- **La matrice des clés s'applique à la requête**, et celle des valeurs à la somme pondérée : (W z)·q = z·(Wᵀ q). Chacune n'est lue qu'une fois par token et par tête, quelle que soit la longueur du contexte.
- **Un bloc de tokens regroupe ses lectures par expert**, et chaque token additionne ses experts dans l'ordre de leurs parts. Lire par blocs donne donc les bits de la lecture un à un.
- **La carte reçoit la tête et les couches sans leurs experts, puis des experts tant qu'il reste de la place** : les plus sollicités du profil d'usage, ou autant dans chaque couche sans profil. Ils
  n'en bougent plus. Le processeur calcule les autres dans les fichiers projetés, et le système garde en mémoire ceux qu'il vient de lire.

La référence est `Mistral4ForCausalLM`, que `tools/gen_dense_reference.py` fait tourner sur un petit modèle aléatoire de trois couches et huit experts. Sur ses 16 tokens, l'écart au plus grand des logits
est de 6·10⁻⁶ pour des valeurs qui montent à 5,8. La carte (Vulkan et HIP) s'écarte du processeur de 10⁻⁶.

Un second modèle aléatoire a les dimensions publiées, mais deux couches seulement (8,7 Go, non conservé). Sur 40 tokens, lire par blocs de 32 donne les bits de la lecture un à un. La carte s'écarte du
processeur de 0,74 en moyenne quadratique pour des logits de 81, et choisit le même premier token 40 fois sur 40, avec 256 ou 100 experts sur elle. Temps par couche et par token (Ryzen 9 3900X, Radeon AI
PRO R9700, une génération de 100 tokens par carte et de 48 sur le processeur, machine partagée) :

| Partie | Vulkan | HIP | Processeur |
|---|---:|---:|---:|
| Attention | 0,46 ms | 0,45 ms | 1,3 ms |
| Quatre experts routés | 0,53 ms | 0,83 ms | 4,9 ms |
| Expert partagé | 0,27 ms | 0,29 ms | 1,1 ms |

Un expert coûte donc neuf fois plus sur le processeur que sur la carte : le débit du vrai modèle dépendra surtout de la part des experts qu'elle garde.

**Les vrais poids n'ont pas été essayés** : la machine de développement n'a pas la place de les recevoir. Leurs en-têtes ont été lus. Tous les tenseurs que le moteur demande y sont, et ceux qu'il ne lit
pas sont ceux des images. Un point reste à confirmer avec eux : `params.json` dit `apply_scale: false`, mais la référence multiplie les scores de l'attention par (0,1·ln 128 + 1)² ≈ 2,2. Le moteur suit la référence.

## Alternatives écartées

- **Étendre le moteur de Mistral 5.** Son cache d'experts serait utile, mais presque rien d'autre ne servirait : ni ses mixers, ni ses formats d'experts, ni ses noyaux de couche entière.
- **Garder les clés et les valeurs.** Le calcul serait plus direct, pour vingt fois la mémoire, et la matrice qui les produit serait lue à chaque token de toute façon.
- **Un cache d'experts sur la carte**, comme celui de Mistral 5. Il demande de mesurer ce qu'il rapporte avec les vrais poids ; le placement fixe, lui, suffit à répondre.

## Conséquences

- Les réglages qui déplacent les experts entre les mémoires n'agissent pas sur ce modèle, et le disent.
- Le plan estime le débit d'après la part des experts sur la carte. Sans profil, elle est leur proportion : 1 070 sur 4 608 avec 32 Go.
- Les images restent refusées. Un modèle qui a des experts sans attention latente, ou l'inverse, des groupes d'experts ou des couches sans experts est refusé aussi.
