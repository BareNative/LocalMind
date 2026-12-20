# 0020. Lire sur le GPU l'activation des feed-forwards et des experts dans une table calculée par le CPU

- **Statut** : proposée
- **Date** : 2026-12-19
- **Tickets et PR liés** : #65

## Contexte

L'activation de Mistral 5, `relu(c · tanh(x / c))²` arrondie en BF16, était calculée par quatre shaders avec le `tanh` du
périphérique, dont Vulkan ne borne la précision que de loin. Sur une GeForce RTX 4060 Ti (pilote 617.42), 512 des 65 282 valeurs
BF16 non NaN donnent un autre résultat que le noyau CPU, pour `c = 16` comme pour `c = 4` : des arrondis qui basculent, et des
résultats sous-normaux remis à zéro. Un arrondi FP8 efface presque toujours ces écarts ; la quantification int8 des experts
entiers (ADR 0016) les amplifie : un seul neurone différent changeait la sortie d'un expert de 3 × 10⁻⁴, et le scénario des
produits Vulkan échouait.

## Décision

Le périphérique **lit l'activation dans une table** : le noyau CPU (`lm::kernels::clampedRelu2`) la calcule pour les 32 768
motifs BF16 positifs ou nuls, une fois par valeur de `c` ; les shaders l'indexent par les 16 bits de leur entrée et rendent zéro
pour une entrée négative. L'entrée est donc une valeur BF16, ce qu'elle est partout dans le moteur : l'activation suit toujours
un produit arrondi.

## Alternatives écartées

- **Un `tanh` plus précis dans le shader** (série, double flottant) : il reste à prouver qu'il donne les bits de la bibliothèque
  C du CPU sur chaque pilote, et il dépend des règles d'arrondi et de contraction du périphérique.
- **Élargir la tolérance du test** : l'écart n'est pas du bruit d'ordre d'addition, et le CPU doit rester la référence
  (ADR 0004).

## Conséquences

Les bits de l'activation ne dépendent plus du périphérique ni de son pilote ; un scénario les compare pour toutes les valeurs
BF16. La table coûte 128 Kio de VRAM par valeur de `c` (quatre au plus, 512 Kio réservés à l'ouverture du périphérique, hors du
budget de placement comme les autres tampons fixes) et une lecture de mémoire par neurone. Les autres fonctions transcendantes
des shaders (`exp` et `log` des mélangeurs et du routeur) gardent la précision du périphérique, comme le dit l'ADR 0018.
